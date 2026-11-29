#!/usr/bin/env python
"""SmartRehab execution-quality model: pooled, exercise-conditioned 3-class Deep TCN.

Classifies one segmented repetition (128 x 18, from ``rep_counter.py``) as
``correct`` / ``fast`` / ``low_amp``.  Labels come from ``quality_dataset.py``
(deterministic time-block labels of the PTED test sessions; Yurtman & Barshan
2014).  This is one IMU modality used for several tasks; it is not multimodal.

Design decisions (fixed, see the project brief):

* ONE pooled model over all reps, conditioned on the exercise by concatenating
  a small learned exercise embedding to the pooled TCN features before the
  MLP head.  Per-exercise models would leave ~28 reps per class per fold.
* Backbone = the Deep TCN encoder of ``train_recognition.py`` (same
  ``TCNBlock``: causal left-padded convolutions, GroupNorm default), new
  3-class head.
* Protocol identical to recognition: subject-level LOSO, one whole training
  subject held out for validation, StandardScaler fitted on train only,
  augmentation in the train loader only, assertion that no subject appears in
  two splits, >= 3 seeds, class-weighted cross-entropy.
* Four verified-contaminated reps are dropped before anything else
  (``CONFIG["contaminated_reps"]``); every drop is checked against
  ``rep_meta.csv`` and written into the results.
* Training uses non-suspect reps only; the held-out subject is evaluated
  twice, on all reps and on non-suspect reps only, and both are reported.

Outputs under ``outputs/quality/<run_name>/``::

    checkpoints/seed<S>_fold<k>.pt         model_state_dict, config, fold, subjects, scaler path
    scalers/standard_scaler_seed<S>_fold<k>.joblib
    results/config.json
            results.csv                    one row per (seed, fold), both evaluations
            results.json                   per-fold rows, per-seed pooled metrics
                                           (per-class, per-exercise, confusion),
                                           mean +/- std over seeds, dropped reps,
                                           config, environment, baseline comparison
            confusion_seed<S>_fold<k>.csv
            confusion_seed<S>_pooled.csv
            predictions_seed<S>.csv        per rep: row, subject, exercise, y_true,
                                           y_pred, confidence, suspect, fold
            train_history_seed<S>_fold<k>.csv
    train.log

Usage::

    python train_quality.py                       # CONFIG defaults, seeds 42 43 44
    python train_quality.py --seeds 42 43 44 45 46 --run_name quality_tcn_5seeds
    python train_quality.py --baselines_json outputs/quality/baselines/results/results.json

Single-rep inference for the deployment pipeline::

    from train_quality import predict_quality
    label, conf = predict_quality(rep_segment_128x18, "e3", "outputs/quality/<run>/checkpoints/seed42_fold1.pt")
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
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
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

from train_recognition import (
    CONFIG as RECOG_CONFIG,
    DATASET_FS_HZ,
    IMUDataset,
    TCNBlock,
    apply_scaler,
    assert_disjoint_subjects,
    count_parameters,
    environment_info,
    fit_scaler,
    loso_folds,
    num_channels,
    set_seed,
    split_train_validation_by_subject,
)

LOG = logging.getLogger("smartrehab.quality.train")

QUALITY_LABELS: List[str] = ["correct", "fast", "low_amp"]

# --------------------------------------------------------------------------- #
# CONFIG: single source of truth.  Model / optimisation / augmentation keys are
# copied from the recognition CONFIG so the backbone and training recipe are
# the same; quality-specific keys follow.
# --------------------------------------------------------------------------- #
_SHARED_KEYS = [
    "fs_hz", "units", "sensor_columns", "lowpass_cutoff_hz", "lowpass_order",
    "epochs", "patience", "batch_size", "lr", "weight_decay", "grad_clip_max_norm", "num_workers",
    "tcn_channels", "tcn_dilations", "kernel_size", "tcn_dropout", "head_hidden", "head_dropout",
    "norm", "group_norm_groups",
    "augment", "aug_noise_prob", "aug_noise_std", "aug_scale_prob", "aug_scale_range",
    "aug_shift_prob", "aug_max_shift", "aug_mask_prob", "aug_mask_len_range",
]
CONFIG: Dict[str, Any] = {k: copy.deepcopy(RECOG_CONFIG[k]) for k in _SHARED_KEYS}
CONFIG.update({
    "task": "execution_quality_3class",
    "exercises": list(RECOG_CONFIG["exercises"]),     # exercise_id indexes this list
    "labels": QUALITY_LABELS,
    "window_size": 128,                                # rep segment length (rep_counter.REP_CONFIG)
    "arrays_dir": "arrays/quality",
    "seeds": [42, 43, 44],
    "seed": 42,                                        # overwritten per seed run
    "exercise_embedding_dim": 8,
    "class_weighted_loss": True,
    "train_on_suspect": False,                         # suspect reps never enter training
    "drop_contaminated": True,
    # Verified mislabelled reps (see arrays/quality/figures/s2_e8.png and
    # s3_e1.png and README).  Rows index rep_meta.csv / X_quality.npy.  Each
    # entry's subject, exercise, label AND start/end sample indices are checked
    # against rep_meta before dropping; any mismatch aborts the run.
    "contaminated_reps": [
        {"row": 285, "subject": "s2", "exercise": "e8", "label": 1, "start": 3244, "end": 3522, "reason": "rest after the fast block plus start of a stray movement (11.2 s), not a rep"},
        {"row": 286, "subject": "s2", "exercise": "e8", "label": 1, "start": 3522, "end": 3678, "reason": "stray movement after the fast block (6.3 s), not a rep"},
        {"row": 316, "subject": "s3", "exercise": "e1", "label": 2, "start": 4307, "end": 4346, "reason": "small bump between reps (1.6 s, range 0.8 vs ~4.5), not a rep"},
        {"row": 321, "subject": "s3", "exercise": "e1", "label": 2, "start": 4866, "end": 4909, "reason": "small bump between reps (1.8 s, range 0.9 vs ~4.5), not a rep"},
    ],
})


def validate_config(cfg: Dict[str, Any]) -> None:
    if cfg["fs_hz"] != DATASET_FS_HZ:
        raise ValueError(f"fs_hz={cfg['fs_hz']} but PTED is {DATASET_FS_HZ} Hz")
    if num_channels(cfg) != 18:
        raise ValueError("expected 18 channels (2 units x 9)")
    if len(cfg["labels"]) != 3:
        raise ValueError("quality task is 3-class")
    if len(cfg["seeds"]) < 3:
        raise ValueError("at least 3 seeds are required for a reportable number")
    if cfg["norm"] not in {"batch", "group", "layer"}:
        raise ValueError("norm must be batch|group|layer")
    if cfg["exercise_embedding_dim"] < 1:
        raise ValueError("exercise_embedding_dim must be >= 1")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

def load_quality_arrays(cfg: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Load arrays/quality/* and apply the verified contamination drops.

    Returns a dict with X (n,128,18), y, groups, exercise_id, duration_s,
    suspect, row (original row index into rep_meta.csv) and ``dropped`` (the
    list of dropped rows with their rep_meta fields).
    """
    d = Path(cfg["arrays_dir"])
    X = np.load(d / "X_quality.npy").astype(np.float32)
    y = np.load(d / "y_quality.npy").astype(np.int64)
    groups = np.load(d / "groups.npy").astype(str)
    ex = np.load(d / "exercise_id.npy").astype(np.int64)
    dur = np.load(d / "rep_duration_s.npy").astype(np.float32)
    suspect = np.load(d / "suspect.npy").astype(bool)
    meta = pd.read_csv(d / "rep_meta.csv")
    n = len(X)
    if not (len(y) == len(groups) == len(ex) == len(dur) == len(suspect) == len(meta) == n):
        raise ValueError("arrays/quality files disagree in length")
    if X.shape[1:] != (cfg["window_size"], num_channels(cfg)):
        raise ValueError(f"expected X shape (n, {cfg['window_size']}, 18), got {X.shape}")
    keep = np.ones(n, dtype=bool)
    dropped: List[Dict[str, Any]] = []
    if cfg["drop_contaminated"]:
        for item in cfg["contaminated_reps"]:
            r = item["row"]
            row = meta.iloc[r]
            same = (row.subject == item["subject"] and row.exercise == item["exercise"] and int(row.label) == item["label"]
                    and int(row.start) == item["start"] and int(row.end) == item["end"])
            if not same:
                raise ValueError(f"contaminated rep {item} does not match rep_meta row {r}: {row.to_dict()}; refusing to drop")
            keep[r] = False
            dropped.append({**item, "rep_meta": {k: (float(v) if isinstance(v, (np.floating, float)) else (int(v) if isinstance(v, (np.integer, int, bool)) else str(v))) for k, v in row.to_dict().items()}})
            LOG.info("dropping contaminated rep row %d (%s/%s label=%s, %.2f s): %s", r, row.subject, row.exercise, QUALITY_LABELS[int(row.label)], row.duration_s, item["reason"])
    out = {"X": X[keep], "y": y[keep], "groups": groups[keep], "exercise_id": ex[keep], "duration_s": dur[keep], "suspect": suspect[keep], "row": np.flatnonzero(keep), "dropped": dropped}
    LOG.info("reps after exclusion: %d (dropped %d); class counts %s; suspect %d", len(out["y"]), len(dropped), np.bincount(out["y"], minlength=3).tolist(), int(out["suspect"].sum()))
    return out


class QualityDataset(IMUDataset):
    """(x, exercise_id, y) triples; augmentation inherited from the recognition dataset."""

    def __init__(self, X: np.ndarray, ex: np.ndarray, y: np.ndarray, cfg: Dict[str, Any], augment: bool = False) -> None:
        super().__init__(X, y, cfg, augment=augment)
        self.ex = torch.tensor(ex, dtype=torch.long)

    def __getitem__(self, idx: int):  # type: ignore[override]
        x, y = super().__getitem__(idx)
        return x, self.ex[idx], y


def make_loader(X: np.ndarray, ex: np.ndarray, y: np.ndarray, cfg: Dict[str, Any], *, shuffle: bool, augment: bool, device: torch.device, seed: int) -> DataLoader:
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(QualityDataset(X, ex, y, cfg, augment=augment), batch_size=cfg["batch_size"], shuffle=shuffle, num_workers=cfg["num_workers"], pin_memory=device.type == "cuda", generator=gen)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #

class QualityTCN(nn.Module):
    """Recognition Deep TCN encoder + exercise embedding + 3-class MLP head.

    Input (B, 128, 18) and exercise ids (B,) -> logits (B, 3).
    """

    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__()
        chans = [num_channels(cfg)] + list(cfg["tcn_channels"])
        self.blocks = nn.Sequential(*[TCNBlock(chans[i], chans[i + 1], cfg["kernel_size"], d, cfg["tcn_dropout"], cfg) for i, d in enumerate(cfg["tcn_dilations"])])
        self.exercise_embedding = nn.Embedding(len(cfg["exercises"]), cfg["exercise_embedding_dim"])
        layers: List[nn.Module] = []
        width = chans[-1] + cfg["exercise_embedding_dim"]
        for hidden in cfg["head_hidden"]:
            layers += [nn.Dropout(cfg["head_dropout"]), nn.Linear(width, hidden), nn.ReLU()]
            width = hidden
        layers += [nn.Dropout(cfg["head_dropout"]), nn.Linear(width, len(cfg["labels"]))]
        self.classifier = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, exercise_id: torch.Tensor) -> torch.Tensor:
        feats = self.blocks(x.transpose(1, 2)).mean(dim=2)          # (B, 128) global average pool
        h = torch.cat([feats, self.exercise_embedding(exercise_id)], dim=1)
        return self.classifier(h)


# --------------------------------------------------------------------------- #
# Loops and metrics
# --------------------------------------------------------------------------- #

def run_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device, optimizer: Optional[torch.optim.Optimizer] = None, grad_clip: float = 0.0) -> float:
    training = optimizer is not None
    model.train(training)
    total, n = 0.0, 0
    with torch.set_grad_enabled(training):
        for x, ex, y in loader:
            x, ex, y = x.to(device), ex.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x, ex), y)
            if training:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            total += loss.item() * y.size(0)
            n += y.size(0)
    return total / max(n, 1)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """(y_true, y_pred, confidence, offline batched latency ms/rep).  Not ESP32 latency."""
    model.eval()
    yt, yp, cf = [], [], []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for x, ex, y in loader:
            p = F.softmax(model(x.to(device), ex.to(device)), dim=1)
            c, k = p.max(dim=1)
            yp.extend(k.cpu().tolist()); cf.extend(c.cpu().tolist()); yt.extend(y.tolist())
    if device.type == "cuda":
        torch.cuda.synchronize()
    return np.asarray(yt), np.asarray(yp), np.asarray(cf, np.float32), (time.perf_counter() - t0) / max(len(yt), 1) * 1000.0


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Accuracy, macro P/R/F1 and per-class P/R/F1 over the 3 quality classes."""
    labels = np.arange(3)
    if len(y_true) == 0:
        return {"n": 0}
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    out = {"n": int(len(y_true)), "accuracy": float(accuracy_score(y_true, y_pred)), "macro_precision": float(p.mean()), "macro_recall": float(r.mean()), "macro_f1": float(f.mean())}
    for i, name in enumerate(QUALITY_LABELS):
        out[f"{name}_precision"], out[f"{name}_recall"], out[f"{name}_f1"], out[f"{name}_support"] = float(p[i]), float(r[i]), float(f[i]), int(s[i])
    return out


def cm_frame(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(3))
    return pd.DataFrame(cm, index=[f"true_{l}" for l in QUALITY_LABELS], columns=[f"pred_{l}" for l in QUALITY_LABELS])


# --------------------------------------------------------------------------- #
# LOSO driver
# --------------------------------------------------------------------------- #

def run_seed(seed: int, data: Dict[str, np.ndarray], cfg: Dict[str, Any], run_dir: Path, device: torch.device) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
    """Full LOSO for one seed.  Returns per-fold rows and the per-rep prediction table."""
    cfg = copy.deepcopy(cfg)
    cfg["seed"] = seed
    X, y, groups, ex, suspect, rows = data["X"], data["y"], data["groups"], data["exercise_id"], data["suspect"], data["row"]
    ckpt_dir, scaler_dir, res_dir = run_dir / "checkpoints", run_dir / "scalers", run_dir / "results"
    fold_rows: List[Dict[str, Any]] = []
    pred_frames: List[pd.DataFrame] = []
    env = environment_info(device)
    for fold, (test_subject, tv_idx, te_idx) in enumerate(loso_folds(groups), start=1):
        set_seed(seed + fold)
        train_mask, val_mask, val_subject = split_train_validation_by_subject(groups[tv_idx], seed=seed + fold)
        tr_idx, va_idx = tv_idx[train_mask], tv_idx[val_mask]
        if not cfg["train_on_suspect"]:
            tr_idx = tr_idx[~suspect[tr_idx]]
            va_idx = va_idx[~suspect[va_idx]]
        train_subjects = sorted(np.unique(groups[tr_idx]).tolist())
        assert_disjoint_subjects(train_subjects, [val_subject], [test_subject])
        LOG.info("seed %d fold %d: train=%s val=%s test=%s  reps train/val/test = %d/%d/%d", seed, fold, train_subjects, val_subject, test_subject, len(tr_idx), len(va_idx), len(te_idx))

        scaler = fit_scaler(X[tr_idx])                                  # TRAIN only
        scaler_path = scaler_dir / f"standard_scaler_seed{seed}_fold{fold}.joblib"
        dump(scaler, scaler_path)
        X_tr, X_va, X_te = (apply_scaler(scaler, X[i]) for i in (tr_idx, va_idx, te_idx))
        train_loader = make_loader(X_tr, ex[tr_idx], y[tr_idx], cfg, shuffle=True, augment=cfg["augment"], device=device, seed=seed + fold)
        val_loader = make_loader(X_va, ex[va_idx], y[va_idx], cfg, shuffle=False, augment=False, device=device, seed=0)
        test_loader = make_loader(X_te, ex[te_idx], y[te_idx], cfg, shuffle=False, augment=False, device=device, seed=0)

        model = QualityTCN(cfg).to(device)
        if cfg["class_weighted_loss"]:
            counts = np.bincount(y[tr_idx], minlength=3).astype(np.float64)
            weights = torch.tensor(counts.sum() / (3.0 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
        else:
            weights = None
        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
        best_val, best_epoch, best_state, stale = float("inf"), 0, copy.deepcopy(model.state_dict()), 0
        history = []
        t0 = time.perf_counter()
        for epoch in range(1, cfg["epochs"] + 1):
            tr_loss = run_epoch(model, train_loader, criterion, device, optimizer, cfg["grad_clip_max_norm"])
            va_loss = run_epoch(model, val_loader, criterion, device)
            history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss, "lr": scheduler.get_last_lr()[0]})
            scheduler.step()
            if va_loss < best_val:
                best_val, best_epoch, stale, best_state = va_loss, epoch, 0, copy.deepcopy(model.state_dict())
            else:
                stale += 1
                if stale >= cfg["patience"]:
                    break
        train_time = time.perf_counter() - t0
        pd.DataFrame(history).to_csv(res_dir / f"train_history_seed{seed}_fold{fold}.csv", index=False)
        model.load_state_dict(best_state)
        torch.save({"model_state_dict": best_state, "config": cfg, "seed": seed, "fold": fold, "test_subject": test_subject, "validation_subject": val_subject,
                    "train_subjects": train_subjects, "scaler_path": str(scaler_path.resolve()), "scaler_filename": scaler_path.name, "best_epoch": best_epoch,
                    "best_val_loss": best_val, "label_names": QUALITY_LABELS, "exercises": cfg["exercises"]}, ckpt_dir / f"seed{seed}_fold{fold}.pt")

        yt, yp, cf, latency = evaluate(model, test_loader, device)
        sus_te = suspect[te_idx]
        m_all = metrics(yt, yp)
        m_ns = metrics(yt[~sus_te], yp[~sus_te])
        cm_frame(yt, yp).to_csv(res_dir / f"confusion_seed{seed}_fold{fold}.csv")
        pred_frames.append(pd.DataFrame({"seed": seed, "fold": fold, "rep_row": rows[te_idx], "subject": groups[te_idx], "exercise": [cfg["exercises"][i] for i in ex[te_idx]],
                                         "y_true": yt, "y_pred": yp, "true_label": [QUALITY_LABELS[i] for i in yt], "pred_label": [QUALITY_LABELS[i] for i in yp],
                                         "confidence": cf, "suspect": sus_te, "correct": (yt == yp).astype(int), "duration_s": data["duration_s"][te_idx]}))
        row = {"seed": seed, "fold": fold, "test_subject": test_subject, "validation_subject": val_subject, "train_subjects": ",".join(train_subjects),
               "n_train": int(len(tr_idx)), "n_val": int(len(va_idx)), "best_epoch": best_epoch, "best_val_loss": best_val, "train_time_s": train_time,
               "offline_batched_latency_ms_per_rep": latency, "latency_device": env["device_name"]}
        row.update({f"all_{k}": v for k, v in m_all.items()})
        row.update({f"nonsuspect_{k}": v for k, v in m_ns.items()})
        fold_rows.append(row)
        LOG.info("seed %d fold %d (%s): all-reps acc=%.3f macroF1=%.3f | non-suspect acc=%.3f macroF1=%.3f | per-class F1 %s | best epoch %d", seed, fold, test_subject,
                 m_all["accuracy"], m_all["macro_f1"], m_ns["accuracy"], m_ns["macro_f1"], [round(m_all[f"{l}_f1"], 3) for l in QUALITY_LABELS], best_epoch)
    preds = pd.concat(pred_frames, ignore_index=True)
    preds.to_csv(res_dir / f"predictions_seed{seed}.csv", index=False)
    cm_frame(preds.y_true.to_numpy(), preds.y_pred.to_numpy()).to_csv(res_dir / f"confusion_seed{seed}_pooled.csv")
    return fold_rows, preds


def summarise_seed(preds: pd.DataFrame, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Pooled-over-folds metrics for one seed: overall, non-suspect, per exercise."""
    out = {"all": metrics(preds.y_true.to_numpy(), preds.y_pred.to_numpy())}
    ns = preds[~preds.suspect]
    out["nonsuspect"] = metrics(ns.y_true.to_numpy(), ns.y_pred.to_numpy())
    out["per_exercise"] = {}
    for e in cfg["exercises"]:
        sub = preds[preds.exercise == e]
        out["per_exercise"][e] = metrics(sub.y_true.to_numpy(), sub.y_pred.to_numpy())
    out["per_subject"] = {s: metrics(g.y_true.to_numpy(), g.y_pred.to_numpy()) for s, g in preds.groupby("subject")}
    out["confusion_pooled"] = confusion_matrix(preds.y_true, preds.y_pred, labels=np.arange(3)).tolist()
    return out


def mean_std(values: Sequence[float]) -> Dict[str, float]:
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=0)), "min": float(v.min()), "max": float(v.max()), "n": int(len(v))}


def aggregate(fold_rows: List[Dict[str, Any]], per_seed: Dict[int, Dict[str, Any]], cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Mean +/- std over seeds of the per-seed pooled metrics, plus per-fold spread."""
    df = pd.DataFrame(fold_rows)
    seeds = sorted(per_seed)
    summary: Dict[str, Any] = {"n_seeds": len(seeds), "seeds": seeds, "std_ddof": 0}
    for scope in ("all", "nonsuspect"):
        summary[scope] = {}
        for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1", *[f"{l}_{m}" for l in QUALITY_LABELS for m in ("precision", "recall", "f1")]):
            summary[scope][k] = mean_std([per_seed[s][scope][k] for s in seeds])
        summary[scope]["per_fold_macro_f1"] = {f"fold{f}": mean_std(df[df.fold == f][f"{scope}_macro_f1"].tolist()) for f in sorted(df.fold.unique())}
        summary[scope]["fold_spread_macro_f1"] = {"min_over_seed_fold": float(df[f"{scope}_macro_f1"].min()), "max_over_seed_fold": float(df[f"{scope}_macro_f1"].max())}
    summary["per_exercise"] = {e: {k: mean_std([per_seed[s]["per_exercise"][e][k] for s in seeds]) for k in ("accuracy", "macro_f1")} for e in cfg["exercises"]}
    summary["per_subject"] = {sub: {k: mean_std([per_seed[s]["per_subject"][sub][k] for s in seeds]) for k in ("accuracy", "macro_f1")} for sub in sorted(per_seed[seeds[0]]["per_subject"])}
    summary["offline_batched_latency_ms_per_rep"] = mean_std(df["offline_batched_latency_ms_per_rep"].tolist())
    summary["quote"] = {scope: f"accuracy ~{100 * summary[scope]['accuracy']['mean']:.1f}% +/- {100 * summary[scope]['accuracy']['std']:.1f}, macro-F1 ~{100 * summary[scope]['macro_f1']['mean']:.1f}% +/- {100 * summary[scope]['macro_f1']['std']:.1f} over {len(seeds)} seeds x 5 LOSO folds" for scope in ("all", "nonsuspect")}
    return summary


def baseline_comparison(summary: Dict[str, Any], baselines_json: Optional[Path]) -> Optional[Dict[str, Any]]:
    """Side-by-side table with baselines_quality.py output, if available."""
    if baselines_json is None or not Path(baselines_json).is_file():
        return None
    b = json.loads(Path(baselines_json).read_text(encoding="utf-8"))
    table = {"tcn_pooled_exercise_conditioned": {"macro_f1_mean": summary["all"]["macro_f1"]["mean"], "macro_f1_std_over_seeds": summary["all"]["macro_f1"]["std"], "accuracy_mean": summary["all"]["accuracy"]["mean"]}}
    for name, res in b.get("baselines", {}).items():
        table[name] = {"macro_f1_mean": res["summary"]["macro_f1"]["mean"], "macro_f1_std_over_seeds": res["summary"]["macro_f1"]["std"], "accuracy_mean": res["summary"]["accuracy"]["mean"], "note": res.get("note", "")}
    best_baseline = max((k for k in table if k != "tcn_pooled_exercise_conditioned"), key=lambda k: table[k]["macro_f1_mean"], default=None)
    verdict = None
    if best_baseline is not None:
        gap = table["tcn_pooled_exercise_conditioned"]["macro_f1_mean"] - table[best_baseline]["macro_f1_mean"]
        noise = max(table["tcn_pooled_exercise_conditioned"]["macro_f1_std_over_seeds"], table[best_baseline]["macro_f1_std_over_seeds"])
        if gap <= 0:
            verdict = f"The best baseline ({best_baseline}) matches or beats the TCN on macro-F1 (gap {100 * gap:+.1f} points). The error types are largely captured by rep duration and amplitude."
        elif gap <= noise:
            verdict = f"The TCN leads the best baseline ({best_baseline}) by {100 * gap:.1f} points, which is within seed noise ({100 * noise:.1f}). Treat them as equivalent."
        else:
            verdict = f"The TCN leads the best baseline ({best_baseline}) by {100 * gap:.1f} points, more than the seed spread ({100 * noise:.1f})."
    return {"table": table, "verdict": verdict, "baselines_json": str(baselines_json)}


# --------------------------------------------------------------------------- #
# Deployment inference
# --------------------------------------------------------------------------- #

class QualityPredictor:
    """Load one checkpoint + scaler once; classify (128, 18) rep segments."""

    def __init__(self, checkpoint_path: Path | str, scaler_path: Optional[Path | str] = None, device: str = "cpu") -> None:
        checkpoint_path = Path(checkpoint_path)
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        self.cfg = ckpt["config"]
        validate_config(self.cfg)
        self.labels: List[str] = list(ckpt["label_names"])
        self.exercises: List[str] = list(ckpt["exercises"])
        self.device = torch.device(device)
        self.model = QualityTCN(self.cfg).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        if scaler_path is None:
            sibling = checkpoint_path.parent.parent / "scalers" / ckpt["scaler_filename"]
            scaler_path = sibling if sibling.is_file() else Path(ckpt["scaler_path"])
        self.scaler = load(scaler_path)

    def predict_proba(self, rep_segment: np.ndarray, exercise_id: int | str) -> np.ndarray:
        seg = np.asarray(rep_segment, dtype=np.float32)
        expected = (self.cfg["window_size"], num_channels(self.cfg))
        if seg.shape != expected:
            raise ValueError(f"rep_segment must have shape {expected} (output of RepCounter), got {seg.shape}")
        if not np.isfinite(seg).all():
            raise ValueError("rep_segment contains NaN or inf")
        ex = self.exercises.index(exercise_id) if isinstance(exercise_id, str) else int(exercise_id)
        if not (0 <= ex < len(self.exercises)):
            raise ValueError(f"exercise_id must be in 0..{len(self.exercises) - 1} or one of {self.exercises}")
        x = torch.from_numpy(apply_scaler(self.scaler, seg)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return F.softmax(self.model(x, torch.tensor([ex], device=self.device)), dim=1)[0].cpu().numpy()

    def predict(self, rep_segment: np.ndarray, exercise_id: int | str) -> Tuple[str, float]:
        p = self.predict_proba(rep_segment, exercise_id)
        k = int(p.argmax())
        return self.labels[k], float(p[k])


def predict_quality(rep_segment: np.ndarray, exercise_id: int | str, checkpoint: Path | str, scaler: Optional[Path | str] = None, device: str = "cpu") -> Tuple[str, float]:
    """Classify ONE rep segment; the entry point the SmartRehab pipeline calls.

    Args:
        rep_segment: (128, 18) segment as produced by ``rep_counter.RepCounter``
            (low-passed, resampled, raw sensor units, channel order u1 then u2).
        exercise_id: exercise index into the checkpoint's ``exercises`` list or
            the exercise name (``"e1"``...), i.e. the recognition model's output.
        checkpoint: a ``seed<S>_fold<k>.pt`` written by this script.
        scaler: matching ``standard_scaler_seed<S>_fold<k>.joblib``; if None the
            one recorded in the checkpoint is used.

    Returns:
        ``(label, confidence)`` with label in ``correct | fast | low_amp``.
    """
    return QualityPredictor(checkpoint, scaler, device).predict(rep_segment, exercise_id)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--arrays_dir", type=Path, default=None)
    p.add_argument("--output_dir", type=Path, default=Path("outputs") / "quality")
    p.add_argument("--run_name", default=None, help="default quality_tcn_<norm>")
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--norm", choices=["batch", "group", "layer"], default=None)
    p.add_argument("--no_augment", action="store_true")
    p.add_argument("--keep_contaminated", action="store_true", help="Do NOT drop the verified contaminated reps (ablation only).")
    p.add_argument("--device", default=None)
    p.add_argument("--baselines_json", type=Path, default=Path("outputs") / "quality" / "baselines" / "results" / "results.json")
    args = p.parse_args(argv)

    cfg = copy.deepcopy(CONFIG)
    for k in ("epochs", "patience", "norm", "seeds"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    if args.arrays_dir is not None:
        cfg["arrays_dir"] = str(args.arrays_dir)
    if args.no_augment:
        cfg["augment"] = False
    if args.keep_contaminated:
        cfg["drop_contaminated"] = False
    validate_config(cfg)
    run_name = args.run_name or f"quality_tcn_{cfg['norm']}"
    run_dir = args.output_dir / run_name
    for d in ("checkpoints", "scalers", "results"):
        (run_dir / d).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "train.log", encoding="utf-8")], force=True)
    LOG.info("command line: %s", " ".join(sys.argv))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    env = environment_info(device)
    LOG.info("environment: %s", json.dumps(env))
    with (run_dir / "results" / "config.json").open("w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)

    data = load_quality_arrays(cfg)
    LOG.info("trainable parameters: %d", count_parameters(QualityTCN(cfg)))
    all_rows: List[Dict[str, Any]] = []
    per_seed: Dict[int, Dict[str, Any]] = {}
    for seed in cfg["seeds"]:
        set_seed(seed)
        rows, preds = run_seed(seed, data, cfg, run_dir, device)
        all_rows.extend(rows)
        per_seed[seed] = summarise_seed(preds, cfg)
        LOG.info("seed %d pooled: all-reps macroF1=%.3f acc=%.3f | non-suspect macroF1=%.3f | per-exercise macroF1 %s", seed, per_seed[seed]["all"]["macro_f1"], per_seed[seed]["all"]["accuracy"], per_seed[seed]["nonsuspect"]["macro_f1"], {e: round(v["macro_f1"], 3) for e, v in per_seed[seed]["per_exercise"].items()})
    df = pd.DataFrame(all_rows)
    df.to_csv(run_dir / "results" / "results.csv", index=False)
    summary = aggregate(all_rows, per_seed, cfg)
    comparison = baseline_comparison(summary, args.baselines_json)
    results = {"run_name": run_name, "task": cfg["task"], "protocol": "subject-level LOSO (s1..s5), one whole training subject held out for validation; scaler and augmentation on train only; suspect reps excluded from training; test evaluated on all reps and on non-suspect reps",
               "n_reps_after_exclusion": int(len(data["y"])), "class_counts_after_exclusion": dict(zip(QUALITY_LABELS, np.bincount(data["y"], minlength=3).tolist())), "dropped_contaminated_reps": data["dropped"],
               "trainable_parameters": count_parameters(QualityTCN(cfg)), "latency_note": "offline_batched_latency_ms_per_rep is batched inference on the training machine (environment.device_name), NOT ESP32 latency.",
               "environment": env, "config": cfg, "folds": all_rows, "per_seed": per_seed, "summary": summary, "baseline_comparison": comparison, "label_names": QUALITY_LABELS}
    with (run_dir / "results" / "results.json").open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=str)
    LOG.info("==================== QUALITY RESULTS (%s) ====================", run_name)
    for scope in ("all", "nonsuspect"):
        LOG.info("%-10s %s", scope, summary["quote"][scope])
        LOG.info("%-10s per-class F1: %s", scope, {l: f"{100 * summary[scope][f'{l}_f1']['mean']:.1f}+/-{100 * summary[scope][f'{l}_f1']['std']:.1f}" for l in QUALITY_LABELS})
    LOG.info("per-exercise macro-F1 (mean+/-std over seeds): %s", {e: f"{100 * v['macro_f1']['mean']:.1f}+/-{100 * v['macro_f1']['std']:.1f}" for e, v in summary["per_exercise"].items()})
    LOG.info("per-subject macro-F1: %s", {s: f"{100 * v['macro_f1']['mean']:.1f}+/-{100 * v['macro_f1']['std']:.1f}" for s, v in summary["per_subject"].items()})
    if comparison:
        LOG.info("baseline comparison: %s", json.dumps(comparison["table"], indent=1))
        LOG.info("VERDICT: %s", comparison["verdict"])
    LOG.info("artefacts in %s", run_dir.resolve())


if __name__ == "__main__":
    main()
