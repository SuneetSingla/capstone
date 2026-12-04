#!/usr/bin/env python
"""SmartRehab exercise recognition: Deep TCN + MLP on the PTED dataset.

One reproducible pipeline for the wearable-IMU exercise-recognition component of
SmartRehab (BNO055 + ESP32 target; trained on the public PTED dataset by
Yurtman & Barshan).  It replaces ``old/train_deeptcn_mlp.py`` and
``old/import.py`` with a single script and three sub-commands:

    build     Build windowed arrays (X.npy, y.npy, groups.npy) from the raw
              PTED folder tree.
    train     Run Leave-One-Subject-Out (LOSO) training + evaluation, either
              straight from the raw dataset (--data_path) or from prebuilt
              arrays (--x_path/--y_path/--groups_path).
    predict   Classify a single saved (128, 18) window with a trained fold
              checkpoint and its scaler (command-line front end of
              :func:`predict`).

Scope (deliberately preliminary, do not widen silently):
    * 5 exercises  e1, e3, e4, e6, e8  -> labels 0..4
    * 2 sensor units u1, u2, 9 channels each  -> 18 channels
    * 25 Hz sampling, window 128 samples (5.12 s), stride 64 (50 % overlap)
    * LOSO across subjects s1..s5

Leakage policy (the most important design decision in this file):
    * The outer split is LOSO by subject.
    * Inside every fold one *whole* training subject is held out for early
      stopping.  A random window split would leak because neighbouring windows
      overlap by 50 %.
    * StandardScaler is fitted on the training windows only, then applied to
      validation and test.  It is saved per fold for deployment.
    * Augmentation runs inside the training DataLoader only.
    * Convolutions are causal (left padding only), so no future samples leak
      into a prediction.

Quick start (from this directory)::

    # (a) build arrays once
    python train_recognition.py build --data_path ../deeptcn_mlpclassifier/physical+therapy+exercises+dataset --output_dir arrays

    # (b) LOSO training + evaluation from the prebuilt arrays
    python train_recognition.py train --x_path arrays/X.npy --y_path arrays/y.npy --groups_path arrays/groups.npy --run_name deeptcn_mlp

    #     ...or directly from the raw dataset
    python train_recognition.py train --data_path ../deeptcn_mlpclassifier/physical+therapy+exercises+dataset

    # (c) single-window inference
    python train_recognition.py predict --window my_window.npy --checkpoint outputs/deeptcn_mlp/checkpoints/deeptcn_mlp_fold_1.pt

    # (c') from Python
    from train_recognition import predict
    label, confidence = predict(window_18ch, "outputs/deeptcn_mlp/checkpoints/deeptcn_mlp_fold_1.pt")

See README.md for the full description of outputs.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from joblib import dump, load
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

# --------------------------------------------------------------------------- #
# Constants that come straight from the dataset description (Description.pdf)
# --------------------------------------------------------------------------- #

#: Sampling rate documented in Description.pdf ("f_s = 25 Hz").  Every place
#: that depends on the sampling rate asserts against this value; a CONFIG that
#: disagrees makes the script fail loudly instead of silently mis-scaling time.
DATASET_FS_HZ: int = 25

#: Column names exactly as they appear in the header row of every test.txt.
#: The leading "time index" column is dropped on purpose.
SENSOR_COLUMNS: List[str] = [
    "acc_x", "acc_y", "acc_z",
    "gyr_x", "gyr_y", "gyr_z",
    "mag_x", "mag_y", "mag_z",
]

#: All subjects present in the PTED release.
ALL_SUBJECTS: List[str] = ["s1", "s2", "s3", "s4", "s5"]

# --------------------------------------------------------------------------- #
# CONFIG: the single source of truth for every hyper-parameter.
# Command-line flags only *override* keys of this dict; the fully resolved dict
# is written to results/config.json and stored inside every checkpoint.
# --------------------------------------------------------------------------- #

CONFIG: Dict[str, Any] = {
    # ---- data / scope --------------------------------------------------- #
    "fs_hz": 25,                                  # must equal DATASET_FS_HZ
    "window_size": 128,                           # 128 / 25 Hz = 5.12 s
    "stride": 64,                                 # 50 % overlap
    "exercises": ["e1", "e3", "e4", "e6", "e8"],  # label i == exercises[i]
    "units": ["u1", "u2"],                        # exactly two units
    "sensor_columns": SENSOR_COLUMNS,             # 9 channels per unit
    "session_file": "test.txt",                   # 10 reps x 3 execution types
    # Optional causal low-pass Butterworth filter applied per recording
    # *before* windowing (and to every window in predict()).  None = off.
    # The base script had no filter, so None preserves its behaviour.
    # If set, it MUST be below Nyquist (fs/2 = 12.5 Hz); validate_config()
    # enforces that.
    "lowpass_cutoff_hz": None,
    "lowpass_order": 4,
    # ---- reproducibility ------------------------------------------------ #
    "seed": 42,
    # ---- optimisation --------------------------------------------------- #
    "epochs": 50,
    "patience": 10,           # early stopping on validation loss
    "batch_size": 32,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "grad_clip_max_norm": 1.0,
    "num_workers": 0,         # 0 keeps the run deterministic on Windows
    # ---- model ---------------------------------------------------------- #
    "tcn_channels": [32, 64, 64, 128],
    "tcn_dilations": [1, 2, 4, 8],
    "kernel_size": 3,
    "tcn_dropout": 0.1,
    "head_hidden": [128, 64],
    "head_dropout": 0.2,
    # Normalisation inside every TCN block: "batch" | "group" | "layer".
    #
    # Trade-off under small-subject LOSO (3 training subjects per fold, since
    # a 4th is the validation subject and the 5th is the test subject):
    #   * BatchNorm estimates running mean/var from mini-batches drawn from the
    #     3 training subjects.  At test time the held-out subject's feature
    #     statistics can differ (subject shift), and the frozen running stats
    #     do not adapt.  With only 3 subjects the running stats are also noisy.
    #   * GroupNorm / LayerNorm normalise each window independently, so they
    #     carry no cross-subject statistics into test time and behave the same
    #     in train and eval mode.  They are also batch-size independent, which
    #     matters for single-window inference on the device.
    #   * BatchNorm usually trains faster and can be folded into the conv
    #     weights for deployment, so it is not automatically worse.
    # The default below was chosen by running the full LOSO protocol with both
    # settings and five seeds each (outputs/norm_comparison.csv, produced by
    # compare_runs.py; per-run details in outputs/*/results/results.json).
    # Mean +/- std over seeds 42..46, augmentation on:
    #     batch : accuracy ~98.1% +/- 1.8   macro-F1 ~97.5% +/- 2.5
    #     group : accuracy ~98.9% +/- 1.7   macro-F1 ~98.8% +/- 1.8
    # The margin is under one point against a seed spread of about two points
    # (single-seed accuracies range 0.956..1.000), so this is a documented
    # engineering choice (batch-size independence suits single-window
    # inference), not an experimental finding.  The base script's BatchNorm
    # behaviour is reproduced with --norm batch.
    "norm": "group",
    "group_norm_groups": 8,
    # ---- augmentation (training loader only) ---------------------------- #
    "augment": True,
    "aug_noise_prob": 0.5,
    "aug_noise_std": 0.02,
    "aug_scale_prob": 0.5,
    "aug_scale_range": [0.9, 1.1],
    "aug_shift_prob": 0.5,
    "aug_max_shift": 8,
    "aug_mask_prob": 0.3,
    "aug_mask_len_range": [4, 12],
}

LOG = logging.getLogger("smartrehab.recognition")


# --------------------------------------------------------------------------- #
# Config validation
# --------------------------------------------------------------------------- #

def validate_config(cfg: Dict[str, Any]) -> None:
    """Fail loudly on any internally inconsistent configuration.

    Every check here protects an assumption baked into the rest of the file:
    the sampling rate, the window duration, the Nyquist limit for the optional
    low-pass filter, the 2-unit / 18-channel scope and the model shape.
    """
    fs = cfg["fs_hz"]
    if fs != DATASET_FS_HZ:
        raise ValueError(
            f"CONFIG fs_hz={fs} but the PTED dataset is sampled at "
            f"{DATASET_FS_HZ} Hz (Description.pdf). Refusing to continue."
        )
    nyquist = fs / 2.0
    cutoff = cfg["lowpass_cutoff_hz"]
    if cutoff is not None:
        if not (0.0 < float(cutoff) < nyquist):
            raise ValueError(
                f"lowpass_cutoff_hz={cutoff} must be in (0, {nyquist}) Hz "
                f"(Nyquist for fs={fs} Hz)."
            )
        if int(cfg["lowpass_order"]) < 1:
            raise ValueError("lowpass_order must be >= 1")

    if cfg["window_size"] <= 0 or cfg["stride"] <= 0:
        raise ValueError("window_size and stride must be positive")
    if cfg["stride"] > cfg["window_size"]:
        raise ValueError("stride larger than window_size would skip samples")
    window_seconds = cfg["window_size"] / fs
    if cfg["window_size"] == 128 and abs(window_seconds - 5.12) > 1e-9:
        # Guard against someone changing fs but keeping the documented 5.12 s.
        raise ValueError(f"128-sample window should be 5.12 s at 25 Hz, got {window_seconds}")

    units = list(cfg["units"])
    if len(units) != 2 or len(set(units)) != 2:
        raise ValueError(f"Exactly two distinct sensor units are required, got {units}")
    if list(cfg["sensor_columns"]) != SENSOR_COLUMNS:
        raise ValueError("sensor_columns must match the PTED header order")
    if num_channels(cfg) != 18:
        raise ValueError(f"Expected 18 channels (2 units x 9), got {num_channels(cfg)}")

    exercises = list(cfg["exercises"])
    if len(exercises) != 5 or len(set(exercises)) != 5:
        raise ValueError(f"Preliminary scope is exactly 5 distinct exercises, got {exercises}")

    if cfg["norm"] not in {"batch", "group", "layer"}:
        raise ValueError(f"norm must be batch|group|layer, got {cfg['norm']!r}")
    if len(cfg["tcn_channels"]) != len(cfg["tcn_dilations"]):
        raise ValueError("tcn_channels and tcn_dilations must have the same length")
    if cfg["norm"] == "group":
        g = int(cfg["group_norm_groups"])
        bad = [c for c in cfg["tcn_channels"] if c % g != 0]
        if bad:
            raise ValueError(f"group_norm_groups={g} does not divide channels {bad}")
    if cfg["epochs"] < 1 or cfg["patience"] < 1 or cfg["batch_size"] < 1:
        raise ValueError("epochs, patience and batch_size must be >= 1")
    lo, hi = cfg["aug_scale_range"]
    if not (0 < lo <= hi):
        raise ValueError("aug_scale_range must satisfy 0 < lo <= hi")
    if cfg["aug_max_shift"] >= cfg["window_size"]:
        raise ValueError("aug_max_shift must be smaller than window_size")


def num_channels(cfg: Dict[str, Any]) -> int:
    """Total input channels = units x sensor columns (2 x 9 = 18)."""
    return len(cfg["units"]) * len(cfg["sensor_columns"])


def num_classes(cfg: Dict[str, Any]) -> int:
    return len(cfg["exercises"])


def label_map(cfg: Dict[str, Any]) -> Dict[str, int]:
    """Exercise name -> integer label, in CONFIG order (e1->0 ... e8->4)."""
    return {name: i for i, name in enumerate(cfg["exercises"])}


def receptive_field(cfg: Dict[str, Any]) -> int:
    """Receptive field of the causal TCN stack in samples."""
    k = cfg["kernel_size"]
    return 1 + sum((k - 1) * d for d in cfg["tcn_dilations"])


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #

def set_seed(seed: int) -> None:
    """Seed python, numpy and torch (CPU + CUDA) and make cuDNN deterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def environment_info(device: torch.device) -> Dict[str, Any]:
    """Record the software/hardware the numbers were produced on."""
    import sklearn  # local import keeps top of file tidy

    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
    }
    return info


# --------------------------------------------------------------------------- #
# Raw-data loading (ported from old/import.py + old/train_deeptcn_mlp.py)
# --------------------------------------------------------------------------- #

def default_data_path() -> Optional[Path]:
    """Best-effort default location of the raw PTED folder.

    Looks next to this script first, then in the sibling deeptcn_mlpclassifier
    project.  Returns None if neither exists; --data_path always wins.
    """
    here = Path(__file__).resolve().parent
    candidates = [
        here / "physical+therapy+exercises+dataset",
        here.parent / "deeptcn_mlpclassifier" / "physical+therapy+exercises+dataset",
    ]
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def lowpass_filter(data: np.ndarray, cfg: Dict[str, Any]) -> np.ndarray:
    """Optional *causal* Butterworth low-pass along time (axis 0).

    Causal (``scipy.signal.lfilter``) rather than zero-phase ``filtfilt`` so
    that the same operator can be run sample-by-sample on the device without
    looking into the future.  No-op when ``lowpass_cutoff_hz`` is None.
    """
    cutoff = cfg["lowpass_cutoff_hz"]
    if cutoff is None:
        return data
    fs = cfg["fs_hz"]
    assert fs == DATASET_FS_HZ, "sampling-rate mismatch reached the filter"
    assert 0.0 < cutoff < fs / 2.0, "cutoff must be below Nyquist"
    from scipy.signal import butter, lfilter  # optional dependency

    b, a = butter(int(cfg["lowpass_order"]), cutoff / (fs / 2.0), btype="low")
    return lfilter(b, a, data, axis=0).astype(np.float32)


def read_unit_file(file_path: Path, cfg: Dict[str, Any]) -> np.ndarray:
    """Read one ``test.txt`` and return a (T, 9) float32 array of sensor columns."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Sensor unit file is missing: {file_path}")
    df = pd.read_csv(file_path, sep=";")
    missing = [c for c in cfg["sensor_columns"] if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing sensor columns {missing} in {file_path}; "
            f"available: {list(df.columns)}"
        )
    return df.loc[:, cfg["sensor_columns"]].to_numpy(dtype=np.float32)


def create_windows(data: np.ndarray, window_size: int, stride: int) -> np.ndarray:
    """Slice a (T, C) sequence into (N, window_size, C) overlapping windows."""
    starts = range(0, len(data) - window_size + 1, stride)
    windows = [data[s : s + window_size] for s in starts]
    if not windows:
        return np.empty((0, window_size, data.shape[1]), dtype=np.float32)
    return np.asarray(windows, dtype=np.float32)


def build_arrays_from_raw(
    data_path: Path, cfg: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (X, y, groups) from the raw PTED tree.

    For every subject and every exercise in scope, the two selected units'
    ``session_file`` are read, truncated to their common length, concatenated
    along the channel axis (u1 channels first, then u2), optionally low-pass
    filtered, and windowed.

    Returns:
        X       float32 (N, window_size, 18)
        y       int64   (N,)  labels 0..4 in CONFIG["exercises"] order
        groups  str     (N,)  subject id per window, used for LOSO
    """
    data_path = Path(data_path)
    if not data_path.is_dir():
        raise FileNotFoundError(f"PTED dataset directory not found: {data_path}")
    lm = label_map(cfg)
    subjects = sorted(p for p in data_path.iterdir() if p.is_dir())
    if not subjects:
        raise ValueError(f"No subject directories under {data_path}")

    X: List[np.ndarray] = []
    y: List[int] = []
    groups: List[str] = []
    for subject_path in subjects:
        for exercise in cfg["exercises"]:
            exercise_path = subject_path / exercise
            if not exercise_path.is_dir():
                raise FileNotFoundError(f"Missing exercise directory: {exercise_path}")
            unit_arrays = [
                read_unit_file(exercise_path / unit / cfg["session_file"], cfg)
                for unit in cfg["units"]
            ]
            common = min(len(a) for a in unit_arrays)
            if common == 0:
                raise ValueError(f"Empty recording for {subject_path.name}/{exercise}")
            lengths = [len(a) for a in unit_arrays]
            if len(set(lengths)) != 1:
                LOG.warning(
                    "%s/%s: unit lengths differ %s, truncating to %d",
                    subject_path.name, exercise, lengths, common,
                )
            data = np.concatenate([a[:common] for a in unit_arrays], axis=1)
            if data.shape[1] != num_channels(cfg):
                raise ValueError(
                    f"Expected {num_channels(cfg)} channels, got {data.shape[1]} "
                    f"for {subject_path.name}/{exercise}"
                )
            data = lowpass_filter(data, cfg)
            windows = create_windows(data, cfg["window_size"], cfg["stride"])
            X.extend(windows)
            y.extend([lm[exercise]] * len(windows))
            groups.extend([subject_path.name] * len(windows))
            LOG.debug("%s/%s: %d samples -> %d windows", subject_path.name, exercise, common, len(windows))

    if not X:
        raise ValueError("No windows created; recordings shorter than window_size?")
    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.int64),
        np.asarray(groups),
    )


def check_arrays(X: np.ndarray, y: np.ndarray, groups: np.ndarray, cfg: Dict[str, Any]) -> None:
    """Sanity-check array shapes/labels/subjects against CONFIG before training."""
    expected = (cfg["window_size"], num_channels(cfg))
    if X.ndim != 3 or X.shape[1:] != expected:
        raise ValueError(f"Expected X shape (N, {expected[0]}, {expected[1]}), got {X.shape}")
    if len(X) != len(y) or len(X) != len(groups):
        raise ValueError("X, y and groups must have the same length")
    labels = np.unique(y)
    if not np.array_equal(labels, np.arange(num_classes(cfg))):
        raise ValueError(f"Expected labels {list(range(num_classes(cfg)))}, got {labels.tolist()}")
    subjects = sorted(np.unique(groups).tolist())
    if subjects != ALL_SUBJECTS:
        raise ValueError(f"Expected subjects {ALL_SUBJECTS} for LOSO, got {subjects}")
    if not np.isfinite(X).all():
        raise ValueError("X contains NaN or inf")


def load_arrays(args: argparse.Namespace, cfg: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Either build arrays from --data_path or load the three .npy files."""
    if args.data_path is not None:
        LOG.info("Building arrays from raw dataset: %s", args.data_path)
        X, y, groups = build_arrays_from_raw(args.data_path, cfg)
    else:
        LOG.info("Loading prebuilt arrays: %s, %s, %s", args.x_path, args.y_path, args.groups_path)
        X = np.load(args.x_path)
        y = np.load(args.y_path)
        groups = np.load(args.groups_path)
    X = X.astype(np.float32)
    y = y.astype(np.int64)
    groups = groups.astype(str)
    check_arrays(X, y, groups, cfg)
    return X, y, groups


# --------------------------------------------------------------------------- #
# Splitting and scaling (no leakage)
# --------------------------------------------------------------------------- #

def loso_folds(groups: np.ndarray) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Leave-One-Subject-Out folds in sorted subject order.

    Returns a list of ``(test_subject, train_val_idx, test_idx)``.
    Equivalent to sklearn's LeaveOneGroupOut but with the subject name exposed.
    """
    folds = []
    for subject in sorted(np.unique(groups).tolist()):
        test_mask = groups == subject
        folds.append((subject, np.flatnonzero(~test_mask), np.flatnonzero(test_mask)))
    return folds


def split_train_validation_by_subject(
    groups_train_val: np.ndarray, seed: int
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Hold out one *whole* subject of the outer-fold training set for validation.

    Windows overlap by 50 %, so a random window split would put near-duplicate
    windows on both sides of the split and make early stopping optimistic.
    Choosing the validation subject with a seeded RNG (seed + fold) keeps the
    behaviour of the base script and is reproducible.

    Returns boolean masks ``(train_mask, val_mask)`` and the validation subject.
    """
    subjects = np.unique(groups_train_val)
    if len(subjects) < 2:
        raise ValueError("Subject-level validation needs >= 2 training subjects")
    rng = np.random.default_rng(seed)
    val_subject = str(rng.choice(subjects))
    val_mask = groups_train_val == val_subject
    return ~val_mask, val_mask, val_subject


def assert_disjoint_subjects(*subject_sets: Sequence[str]) -> None:
    """Hard guarantee that no subject appears in more than one split."""
    seen: set = set()
    for s in subject_sets:
        s = set(s)
        if seen & s:
            raise AssertionError(f"Subject leakage between splits: {seen & s}")
        seen |= s


def fit_scaler(X_train: np.ndarray) -> StandardScaler:
    """Fit a per-channel StandardScaler on TRAIN windows only."""
    return StandardScaler().fit(X_train.reshape(-1, X_train.shape[-1]))


def apply_scaler(scaler: StandardScaler, X: np.ndarray) -> np.ndarray:
    """Apply a fitted scaler to an (N, T, C) or (T, C) array."""
    shape = X.shape
    out = scaler.transform(X.reshape(-1, shape[-1])).reshape(shape)
    return out.astype(np.float32)


# --------------------------------------------------------------------------- #
# Dataset + augmentation
# --------------------------------------------------------------------------- #

class IMUDataset(Dataset):
    """Windows + labels; augmentation is opt-in and used for the TRAIN loader only."""

    def __init__(self, X: np.ndarray, y: np.ndarray, cfg: Dict[str, Any], augment: bool = False) -> None:
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.cfg = cfg
        self.augment = augment

    def __len__(self) -> int:
        return len(self.X)

    def augment_window(self, x: torch.Tensor) -> torch.Tensor:
        """Mild IMU augmentation on one standardised (T, C) window.

        Same four operations as the base script, parameters from CONFIG:
        Gaussian jitter, magnitude scaling, small circular time shift and a
        short time mask (zero == training-fold mean after standardisation).
        """
        cfg = self.cfg
        if torch.rand(1).item() < cfg["aug_noise_prob"]:
            x = x + torch.randn_like(x) * cfg["aug_noise_std"]
        if torch.rand(1).item() < cfg["aug_scale_prob"]:
            lo, hi = cfg["aug_scale_range"]
            x = x * torch.empty(1).uniform_(lo, hi)
        if torch.rand(1).item() < cfg["aug_shift_prob"]:
            m = int(cfg["aug_max_shift"])
            shift = int(torch.randint(-m, m + 1, (1,)).item())
            x = torch.roll(x, shifts=shift, dims=0)
        if torch.rand(1).item() < cfg["aug_mask_prob"]:
            T = x.shape[0]
            lo, hi = cfg["aug_mask_len_range"]
            length = min(int(torch.randint(lo, hi + 1, (1,)).item()), T)
            start = int(torch.randint(0, T - length + 1, (1,)).item())
            x[start : start + length, :] = 0.0
        return x

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.X[idx].clone()
        if self.augment:
            x = self.augment_window(x)
        return x, self.y[idx]


def make_loader(
    X: np.ndarray, y: np.ndarray, cfg: Dict[str, Any], *, shuffle: bool, augment: bool, device: torch.device, seed: int
) -> DataLoader:
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(
        IMUDataset(X, y, cfg, augment=augment),
        batch_size=cfg["batch_size"],
        shuffle=shuffle,
        num_workers=cfg["num_workers"],
        pin_memory=device.type == "cuda",
        generator=gen,
    )


# --------------------------------------------------------------------------- #
# Model: causal Deep TCN + MLP head
# --------------------------------------------------------------------------- #

class CausalConv1d(nn.Module):
    """1-D convolution with LEFT padding only, so output[t] sees inputs <= t."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.left_padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, dilation=dilation, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.left_padding, 0)))


def make_norm(kind: str, channels: int, cfg: Dict[str, Any]) -> nn.Module:
    """Normalisation layer selected by CONFIG["norm"] (see trade-off note there)."""
    if kind == "batch":
        return nn.BatchNorm1d(channels)
    if kind == "group":
        return nn.GroupNorm(num_groups=int(cfg["group_norm_groups"]), num_channels=channels)
    if kind == "layer":
        # GroupNorm with a single group == LayerNorm over (C, T) per sample.
        return nn.GroupNorm(num_groups=1, num_channels=channels)
    raise ValueError(f"unknown norm {kind!r}")


class TCNBlock(nn.Module):
    """causal conv -> norm -> ReLU -> dropout, plus a 1x1 residual, then ReLU."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float, cfg: Dict[str, Any]) -> None:
        super().__init__()
        self.conv = CausalConv1d(in_ch, out_ch, kernel_size, dilation)
        self.norm = make_norm(cfg["norm"], out_ch, cfg)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.residual = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.dropout(self.relu(self.norm(self.conv(x))))
        return self.relu(out + self.residual(x))


class DeepTCNMLP(nn.Module):
    """Stack of dilated causal TCN blocks, global average pooling, MLP classifier.

    Input  (B, T=128, C=18)  ->  logits (B, 5).
    """

    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__()
        chans = [num_channels(cfg)] + list(cfg["tcn_channels"])
        self.blocks = nn.Sequential(
            *[
                TCNBlock(chans[i], chans[i + 1], cfg["kernel_size"], d, cfg["tcn_dropout"], cfg)
                for i, d in enumerate(cfg["tcn_dilations"])
            ]
        )
        layers: List[nn.Module] = []
        width = chans[-1]
        for hidden in cfg["head_hidden"]:
            layers += [nn.Dropout(cfg["head_dropout"]), nn.Linear(width, hidden), nn.ReLU()]
            width = hidden
        layers += [nn.Dropout(cfg["head_dropout"]), nn.Linear(width, num_classes(cfg))]
        self.classifier = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)          # (B, C, T) for Conv1d
        x = self.blocks(x)             # (B, 128, T)
        x = x.mean(dim=2)              # global average pooling over time
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- #
# Training / evaluation loops
# --------------------------------------------------------------------------- #

def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    grad_clip: float = 0.0,
) -> float:
    """One pass over ``loader``; trains when ``optimizer`` is given. Returns mean loss."""
    training = optimizer is not None
    model.train(training)
    total, n = 0.0, 0
    with torch.set_grad_enabled(training):
        for inputs, labels in loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs), labels)
            if training:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                optimizer.step()
            total += loss.item() * labels.size(0)
            n += labels.size(0)
    return total / max(n, 1)


def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Predict every window in ``loader``.

    Returns ``(y_true, y_pred, confidence, latency_ms_per_window)``.

    LATENCY HONESTY: the latency is *offline, batched* inference on the
    training machine (GPU or CPU, recorded in results.json), including host to
    device transfer, divided by the number of windows.  It is NOT the latency
    of the ESP32 / on-device pipeline.  Real edge latency is future work and
    must be measured on the target hardware.
    """
    model.eval()
    y_true, y_pred, conf = [], [], []
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        for inputs, labels in loader:
            probs = F.softmax(model(inputs.to(device, non_blocking=True)), dim=1)
            c, p = probs.max(dim=1)
            y_pred.extend(p.cpu().tolist())
            conf.extend(c.cpu().tolist())
            y_true.extend(labels.tolist())
    if device.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - start) / max(len(y_true), 1) * 1000.0
    return np.asarray(y_true), np.asarray(y_pred), np.asarray(conf, dtype=np.float32), latency_ms


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> Dict[str, float]:
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(n_classes), average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f1),
    }


# --------------------------------------------------------------------------- #
# LOSO driver
# --------------------------------------------------------------------------- #

def train_loso(X: np.ndarray, y: np.ndarray, groups: np.ndarray, cfg: Dict[str, Any], run_dir: Path, device: torch.device) -> Dict[str, Any]:
    """Run the full LOSO protocol and write every artefact under ``run_dir``.

    Directory layout::

        run_dir/
          checkpoints/<run>_fold_k.pt   best-val checkpoint per fold
          scalers/standard_scaler_fold_k.joblib
          results/config.json           resolved CONFIG
                  results.csv           per-fold metrics
                  results.json          per-fold + mean/std + config + env
                  confusion_matrix_fold_k.{npy,csv}
                  confusion_matrix_sum_all_folds.csv
                  predictions_fold_k.csv  y_true / y_pred / confidence per window
                  train_history_fold_k.csv
    """
    ckpt_dir, scaler_dir, res_dir = run_dir / "checkpoints", run_dir / "scalers", run_dir / "results"
    for d in (ckpt_dir, scaler_dir, res_dir):
        d.mkdir(parents=True, exist_ok=True)
    with (res_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    n_cls = num_classes(cfg)
    exercises = list(cfg["exercises"])
    env = environment_info(device)
    LOG.info("Environment: %s", json.dumps(env))
    LOG.info("Trainable parameters: %d", count_parameters(DeepTCNMLP(cfg)))
    LOG.info("TCN receptive field: %d samples = %.2f s", receptive_field(cfg), receptive_field(cfg) / cfg["fs_hz"])

    fold_rows: List[Dict[str, Any]] = []
    cm_sum = np.zeros((n_cls, n_cls), dtype=np.int64)
    run_name = run_dir.name

    for fold, (test_subject, tv_idx, te_idx) in enumerate(loso_folds(groups), start=1):
        LOG.info("========== Fold %d / test subject %s ==========", fold, test_subject)
        set_seed(cfg["seed"] + fold)  # per-fold seed so folds are independent yet reproducible

        train_mask, val_mask, val_subject = split_train_validation_by_subject(groups[tv_idx], seed=cfg["seed"] + fold)
        tr_idx, va_idx = tv_idx[train_mask], tv_idx[val_mask]
        train_subjects = sorted(np.unique(groups[tr_idx]).tolist())
        assert_disjoint_subjects(train_subjects, [val_subject], [test_subject])
        LOG.info("train subjects=%s  val subject=%s  test subject=%s", train_subjects, val_subject, test_subject)
        LOG.info("windows: train=%d val=%d test=%d", len(tr_idx), len(va_idx), len(te_idx))

        # Scaler: fit on TRAIN only, apply to val/test, persist for deployment.
        scaler = fit_scaler(X[tr_idx])
        X_tr, X_va, X_te = (apply_scaler(scaler, X[i]) for i in (tr_idx, va_idx, te_idx))
        scaler_path = scaler_dir / f"standard_scaler_fold_{fold}.joblib"
        dump(scaler, scaler_path)

        # Augmentation ONLY on the training loader.
        train_loader = make_loader(X_tr, y[tr_idx], cfg, shuffle=True, augment=cfg["augment"], device=device, seed=cfg["seed"] + fold)
        val_loader = make_loader(X_va, y[va_idx], cfg, shuffle=False, augment=False, device=device, seed=0)
        test_loader = make_loader(X_te, y[te_idx], cfg, shuffle=False, augment=False, device=device, seed=0)

        model = DeepTCNMLP(cfg).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])

        best_val, best_epoch, best_state, stale = float("inf"), 0, copy.deepcopy(model.state_dict()), 0
        history: List[Dict[str, float]] = []
        t0 = time.perf_counter()
        for epoch in range(1, cfg["epochs"] + 1):
            tr_loss = run_epoch(model, train_loader, criterion, device, optimizer, cfg["grad_clip_max_norm"])
            va_loss = run_epoch(model, val_loader, criterion, device)
            lr_now = scheduler.get_last_lr()[0]
            scheduler.step()
            history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss, "lr": lr_now})
            LOG.info("epoch %3d  train_loss=%.4f  val_loss=%.4f  lr=%.2e", epoch, tr_loss, va_loss, lr_now)
            if va_loss < best_val:
                best_val, best_epoch, stale = va_loss, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                stale += 1
                if stale >= cfg["patience"]:
                    LOG.info("early stopping at epoch %d (best epoch %d)", epoch, best_epoch)
                    break
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_time = time.perf_counter() - t0
        pd.DataFrame(history).to_csv(res_dir / f"train_history_fold_{fold}.csv", index=False)

        model.load_state_dict(best_state)
        ckpt_path = ckpt_dir / f"{run_name}_fold_{fold}.pt"
        torch.save(
            {
                "model_state_dict": best_state,
                "fold": fold,
                "test_subject": test_subject,
                "validation_subject": val_subject,
                "train_subjects": train_subjects,
                "config": cfg,
                "scaler_path": str(scaler_path.resolve()),
                "scaler_filename": scaler_path.name,
                "best_val_loss": best_val,
                "best_epoch": best_epoch,
                "label_names": exercises,
            },
            ckpt_path,
        )

        y_true, y_pred, conf, latency_ms = evaluate(model, test_loader, device)
        metrics = compute_metrics(y_true, y_pred, n_cls)
        cm = confusion_matrix(y_true, y_pred, labels=np.arange(n_cls))
        cm_sum += cm
        np.save(res_dir / f"confusion_matrix_fold_{fold}.npy", cm)
        pd.DataFrame(cm, index=[f"true_{e}" for e in exercises], columns=[f"pred_{e}" for e in exercises]).to_csv(
            res_dir / f"confusion_matrix_fold_{fold}.csv"
        )
        pd.DataFrame(
            {
                "window_index": te_idx,          # index into the full X array
                "subject": groups[te_idx],
                "y_true": y_true,
                "y_pred": y_pred,
                "true_exercise": [exercises[i] for i in y_true],
                "pred_exercise": [exercises[i] for i in y_pred],
                "confidence": conf,
                "correct": (y_true == y_pred).astype(int),
            }
        ).to_csv(res_dir / f"predictions_fold_{fold}.csv", index=False)

        row = {
            "fold": fold,
            "test_subject": test_subject,
            "validation_subject": val_subject,
            "train_subjects": ",".join(train_subjects),
            **metrics,
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "train_time_s": train_time,
            "offline_batched_latency_ms_per_window": latency_ms,
            "latency_device": env["device_name"],
            "n_test_windows": int(len(te_idx)),
        }
        fold_rows.append(row)
        LOG.info("fold %d: acc=%.4f  macroP=%.4f  macroR=%.4f  macroF1=%.4f", fold, metrics["accuracy"], metrics["macro_precision"], metrics["macro_recall"], metrics["macro_f1"])
        LOG.info("confusion matrix (rows=true, cols=pred, order %s):\n%s", exercises, cm)
        LOG.info("train time %.1f s; offline batched latency %.4f ms/window on %s", train_time, latency_ms, env["device_name"])

    # ---- aggregate ------------------------------------------------------ #
    df = pd.DataFrame(fold_rows)
    df.to_csv(res_dir / "results.csv", index=False)
    pd.DataFrame(cm_sum, index=[f"true_{e}" for e in exercises], columns=[f"pred_{e}" for e in exercises]).to_csv(
        res_dir / "confusion_matrix_sum_all_folds.csv"
    )
    metric_keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "offline_batched_latency_ms_per_window", "train_time_s"]
    summary = {k: {"mean": float(df[k].mean()), "std": float(df[k].std(ddof=0)), "min": float(df[k].min()), "max": float(df[k].max())} for k in metric_keys}
    results = {
        "run_name": run_name,
        "protocol": "LOSO over s1..s5; one whole training subject held out for validation in each fold",
        "std_ddof": 0,
        "n_folds": len(fold_rows),
        "n_windows_total": int(len(X)),
        "trainable_parameters": count_parameters(DeepTCNMLP(cfg)),
        "receptive_field_samples": receptive_field(cfg),
        "latency_note": (
            "offline_batched_latency_ms_per_window is batched inference on the "
            "training machine (see environment.device_name), NOT on-device ESP32 "
            "latency. Edge latency is future work."
        ),
        "environment": env,
        "config": cfg,
        "folds": fold_rows,
        "summary": summary,
        "confusion_matrix_sum_all_folds": cm_sum.tolist(),
        "label_names": exercises,
    }
    with (res_dir / "results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    LOG.info("==================== LOSO RESULTS (%s) ====================", run_name)
    for r in fold_rows:
        LOG.info("fold %d (test %s, val %s): acc=%.4f P=%.4f R=%.4f F1=%.4f", r["fold"], r["test_subject"], r["validation_subject"], r["accuracy"], r["macro_precision"], r["macro_recall"], r["macro_f1"])
    for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
        LOG.info("mean %-16s = %.4f +/- %.4f (std ddof=0)", k, summary[k]["mean"], summary[k]["std"])
    LOG.info("mean LOSO accuracy = %.2f%%", 100.0 * summary["accuracy"]["mean"])
    LOG.info("offline batched latency on %s: %.4f ms/window (not ESP32 latency)", env["device_name"], summary["offline_batched_latency_ms_per_window"]["mean"])
    LOG.info("artefacts written to %s", run_dir.resolve())
    return results


# --------------------------------------------------------------------------- #
# Deployment inference
# --------------------------------------------------------------------------- #

class Predictor:
    """Loads one fold checkpoint + scaler once and classifies (128, 18) windows.

    Use this in the SmartRehab runtime instead of :func:`predict` when many
    windows are classified, so the model is not re-loaded per window.
    """

    def __init__(self, checkpoint_path: Path | str, scaler_path: Optional[Path | str] = None, device: str = "cpu") -> None:
        checkpoint_path = Path(checkpoint_path)
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        self.cfg: Dict[str, Any] = ckpt["config"]
        validate_config(self.cfg)
        self.label_names: List[str] = list(ckpt["label_names"])
        self.device = torch.device(device)
        self.model = DeepTCNMLP(self.cfg).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        if scaler_path is None:
            # Prefer the scaler next to the checkpoint (portable layout), else
            # the absolute path recorded at training time.
            sibling = checkpoint_path.parent.parent / "scalers" / ckpt["scaler_filename"]
            scaler_path = sibling if sibling.is_file() else Path(ckpt["scaler_path"])
        self.scaler: StandardScaler = load(scaler_path)
        self.fold = ckpt["fold"]
        self.test_subject = ckpt["test_subject"]

    def predict_proba(self, window_18ch: np.ndarray) -> np.ndarray:
        """Class probabilities (5,) for one raw (128, 18) window in sensor units."""
        cfg = self.cfg
        expected = (cfg["window_size"], num_channels(cfg))
        w = np.asarray(window_18ch, dtype=np.float32)
        if w.shape != expected:
            raise ValueError(f"window must have shape {expected} (u1 acc/gyr/mag then u2 acc/gyr/mag), got {w.shape}")
        if not np.isfinite(w).all():
            raise ValueError("window contains NaN or inf")
        assert cfg["fs_hz"] == DATASET_FS_HZ, "checkpoint was trained at a different sampling rate"
        w = lowpass_filter(w, cfg)          # no-op unless the checkpoint used a filter
        w = apply_scaler(self.scaler, w)    # same per-fold scaler as training
        with torch.no_grad():
            logits = self.model(torch.from_numpy(w).unsqueeze(0).to(self.device))
            return F.softmax(logits, dim=1)[0].cpu().numpy()

    def predict(self, window_18ch: np.ndarray) -> Tuple[str, float]:
        """Return ``(exercise_name, confidence)`` e.g. ``("e8", 0.97)``."""
        probs = self.predict_proba(window_18ch)
        idx = int(probs.argmax())
        return self.label_names[idx], float(probs[idx])


def predict(
    window_18ch: np.ndarray,
    checkpoint_path: Path | str,
    scaler_path: Optional[Path | str] = None,
    device: str = "cpu",
) -> Tuple[str, float]:
    """Classify ONE raw (128, 18) window; the function the SmartRehab pipeline calls.

    Args:
        window_18ch: array of shape (128, 18) in raw sensor units, channel order
            ``u1[acc_xyz, gyr_xyz, mag_xyz], u2[acc_xyz, gyr_xyz, mag_xyz]``,
            sampled at 25 Hz.
        checkpoint_path: a ``*_fold_k.pt`` file written by ``train``.
        scaler_path: the matching ``standard_scaler_fold_k.joblib``.  If None
            the scaler recorded in the checkpoint is used.
        device: "cpu" (default, matches deployment) or "cuda".

    Returns:
        ``(label, confidence)`` where ``label`` is the exercise name
        (``"e1"|"e3"|"e4"|"e6"|"e8"``) and ``confidence`` the softmax
        probability of that class.  The integer label is
        ``checkpoint["label_names"].index(label)``.
    """
    return Predictor(checkpoint_path, scaler_path, device).predict(window_18ch)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def apply_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """Copy CONFIG and apply the command-line overrides that were actually given."""
    cfg = copy.deepcopy(cfg)
    for key in ("seed", "epochs", "patience", "batch_size", "lr", "weight_decay", "norm", "fs_hz", "window_size", "stride", "lowpass_cutoff_hz", "tcn_dropout"):
        value = getattr(args, key, None)
        if value is not None:
            cfg[key] = value
    if getattr(args, "no_augment", False):
        cfg["augment"] = False
    if getattr(args, "units", None):
        cfg["units"] = list(args.units)
    if getattr(args, "session_file", None):
        cfg["session_file"] = args.session_file
    return cfg


def setup_logging(log_file: Optional[Path] = None) -> None:
    handlers: List[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers, force=True)


def add_common_data_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data_path", type=Path, default=None, help="Raw PTED root (folder with s1..s5). Builds arrays on the fly.")
    p.add_argument("--units", nargs="+", default=None, help="Exactly two units (default from CONFIG: u1 u2).")
    p.add_argument("--session_file", default=None, help="Per-unit file to read (default test.txt).")
    p.add_argument("--window_size", type=int, default=None)
    p.add_argument("--stride", type=int, default=None)
    p.add_argument("--fs_hz", type=int, default=None, help="Sampling rate; anything but 25 fails on purpose.")
    p.add_argument("--lowpass_cutoff_hz", type=float, default=None, help="Optional causal low-pass cutoff (< 12.5 Hz).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    pb = sub.add_parser("build", help="Build X.npy / y.npy / groups.npy from the raw dataset.")
    add_common_data_args(pb)
    pb.add_argument("--output_dir", type=Path, default=Path("arrays"))

    pt = sub.add_parser("train", help="LOSO training + evaluation.")
    add_common_data_args(pt)
    pt.add_argument("--x_path", type=Path, default=Path("arrays/X.npy"))
    pt.add_argument("--y_path", type=Path, default=Path("arrays/y.npy"))
    pt.add_argument("--groups_path", type=Path, default=Path("arrays/groups.npy"))
    pt.add_argument("--output_dir", type=Path, default=Path("outputs"))
    pt.add_argument("--run_name", default=None, help="Sub-folder under --output_dir (default deeptcn_mlp_<norm>).")
    pt.add_argument("--seed", type=int, default=None)
    pt.add_argument("--epochs", type=int, default=None)
    pt.add_argument("--patience", type=int, default=None)
    pt.add_argument("--batch_size", type=int, default=None)
    pt.add_argument("--lr", type=float, default=None)
    pt.add_argument("--weight_decay", type=float, default=None)
    pt.add_argument("--tcn_dropout", type=float, default=None)
    pt.add_argument("--norm", choices=["batch", "group", "layer"], default=None, help="TCN normalisation (see CONFIG comment).")
    pt.add_argument("--no_augment", action="store_true", help="Disable training-time augmentation.")
    pt.add_argument("--device", default=None, help="cuda | cpu (default: cuda if available).")

    pp = sub.add_parser("predict", help="Classify one saved (128, 18) window.")
    pp.add_argument("--window", type=Path, required=True, help=".npy file holding one (128, 18) raw window.")
    pp.add_argument("--checkpoint", type=Path, required=True)
    pp.add_argument("--scaler", type=Path, default=None, help="Defaults to the scaler recorded in the checkpoint.")
    pp.add_argument("--device", default="cpu")
    return parser


def cmd_build(args: argparse.Namespace) -> None:
    setup_logging()
    cfg = apply_overrides(CONFIG, args)
    validate_config(cfg)
    data_path = args.data_path or default_data_path()
    if data_path is None:
        raise SystemExit("--data_path is required (raw PTED folder not found automatically)")
    X, y, groups = build_arrays_from_raw(data_path, cfg)
    check_arrays(X, y, groups, cfg)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "X.npy", X)
    np.save(args.output_dir / "y.npy", y)
    np.save(args.output_dir / "groups.npy", groups)
    meta = {
        "source": str(Path(data_path).resolve()),
        "X_shape": list(X.shape),
        "class_counts": {cfg["exercises"][int(k)]: int(v) for k, v in zip(*np.unique(y, return_counts=True))},
        "subject_counts": {str(k): int(v) for k, v in zip(*np.unique(groups, return_counts=True))},
        "config": cfg,
    }
    with (args.output_dir / "arrays_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    LOG.info("X %s  y %s  groups %s", X.shape, y.shape, groups.shape)
    LOG.info("class counts %s", meta["class_counts"])
    LOG.info("subject counts %s", meta["subject_counts"])
    LOG.info("saved to %s", args.output_dir.resolve())


def cmd_train(args: argparse.Namespace) -> None:
    cfg = apply_overrides(CONFIG, args)
    validate_config(cfg)
    run_name = args.run_name or f"deeptcn_mlp_{cfg['norm']}"
    run_dir = args.output_dir / run_name
    setup_logging(run_dir / "train.log")
    LOG.info("command line: %s", " ".join(sys.argv))
    set_seed(cfg["seed"])
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.data_path is None and not args.x_path.is_file():
        auto = default_data_path()
        if auto is None:
            raise SystemExit(f"{args.x_path} not found and no --data_path given")
        LOG.info("prebuilt arrays not found, falling back to raw dataset at %s", auto)
        args.data_path = auto
    X, y, groups = load_arrays(args, cfg)
    LOG.info("X %s  labels %s  subjects %s  device %s", X.shape, np.unique(y).tolist(), np.unique(groups).tolist(), device)
    train_loso(X, y, groups, cfg, run_dir, device)


def cmd_predict(args: argparse.Namespace) -> None:
    setup_logging()
    window = np.load(args.window)
    label, confidence = predict(window, args.checkpoint, args.scaler, device=args.device)
    print(json.dumps({"label": label, "confidence": confidence}))


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    {"build": cmd_build, "train": cmd_train, "predict": cmd_predict}[args.command](args)


if __name__ == "__main__":
    main()
