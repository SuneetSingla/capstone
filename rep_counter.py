#!/usr/bin/env python
"""SmartRehab repetition counter / segmenter for PTED recordings (25 Hz, 18 ch).

Standalone module for this workspace. It shares the data-loading code and the
sampling-rate constant with ``train_recognition.py`` and has no dependency on
any other project folder.

Pipeline for one recording of shape (T, 18)::

    1. standardise every channel (z-score) so channel selection is unit-free
    2. zero-phase Butterworth low-pass (offline only, filtfilt is non-causal)
    3. pick ONE reference channel by PERIODICITY: the channel whose
       autocorrelation rises most after its first trough within the plausible
       rep-period range.  This is unit-free (channels are z-scored first),
       label-free, and ignores channels that merely drift.  The earlier
       "low-frequency energy" criterion is kept as an option because it is the
       ablation in rep_counter_eval.py: it saturates near 1.0 for every channel
       and picked drifting magnetometer axes.  A fixed channel can be forced.
    4. peaks and valleys with scipy.find_peaks; minimum spacing and
       prominence are given in PHYSICAL units (seconds, fraction of range)
       and converted with the asserted 25 Hz sampling rate
    5. one repetition per detected peak, bounded by the neighbouring valleys
       (or the recording start/end for the first/last rep, so edge reps are
       not dropped)
    6. every rep is resampled to a fixed length (no zero padding, so the
       segment carries no artificial duration cue); the true duration is
       returned separately

Ground truth for evaluation comes from the PTED protocol (Description.pdf):
``test.txt`` has 10 repetitions x 3 execution types = 30 reps, and
``template_session.txt`` has 3 x 3 = 9 reps.  See ``rep_counter_eval.py``.

Usage::

    python rep_counter.py --subject s1 --exercise e1                 # count one recording
    python rep_counter.py --subject s1 --exercise e1 --plot seg.png  # and draw it
    python rep_counter.py --all                                      # all 25 test sessions

    from rep_counter import RepCounter, load_recording
    rc = RepCounter()                     # REP_CONFIG defaults, prints resolved params
    result = rc.process(load_recording("s1", "e1"))
    result.count, result.boundaries, result.segments.shape
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

from train_recognition import (
    CONFIG as RECOG_CONFIG,
    DATASET_FS_HZ,
    SENSOR_COLUMNS,
    default_data_path,
    read_unit_file,
)

LOG = logging.getLogger("smartrehab.repcounter")

#: Channel names in the order produced by load_recording(): u1 then u2.
CHANNEL_NAMES: List[str] = [f"{u}_{c}" for u in RECOG_CONFIG["units"] for c in SENSOR_COLUMNS]

#: Protocol rep counts per session file (Description.pdf).
PROTOCOL_REPS: Dict[str, int] = {"test.txt": 30, "template_session.txt": 9}

# --------------------------------------------------------------------------- #
# Single source of truth for rep-counter parameters.  Everything is in
# physical units; samples are derived from fs at construction time and
# printed, so a wrong sampling rate cannot silently rescale the algorithm.
#
# Provenance of the numeric defaults (see rep_counter_eval.py, 2026-09-07):
# starting from physiological priors (rep motion well below ~1.5 Hz, peaks at
# least ~1.5 s apart), a small grid was searched per LOSO fold on the four
# TRAINING subjects only, by count MAE against the protocol truth.  All five
# folds chose the same values: cutoff 0.75 Hz, minimum spacing 2.0 s,
# prominence 0.15, no detrending.  Those are shipped below.  The number to
# quote is therefore the pooled HELD-OUT error from that procedure
# (outputs/rep_counter_eval.json -> loso_parameter_selection), not the error
# of these defaults re-evaluated on all recordings, which is in-sample.
# --------------------------------------------------------------------------- #
REP_CONFIG: Dict[str, Any] = {
    "fs_hz": 25,                      # must equal DATASET_FS_HZ
    "lowpass_cutoff_hz": 0.75,        # < Nyquist (12.5 Hz); rep motion is slow
    "filter_order": 4,
    "min_rep_period_s": 2.0,          # minimum spacing between two peaks
    "min_prominence_frac": 0.15,      # of the filtered signal's peak-to-peak range
    "max_rep_period_s": 20.0,         # longest plausible rep; upper lag of the ACF search
    "channel_selection": "periodicity",  # "periodicity" | "low_freq_energy"
    "reference_channel": None,        # None = automatic; or a name from CHANNEL_NAMES
    "detrend_window_s": None,         # None = off; else moving-mean window removed from the
                                      # reference signal before peak detection (block offsets)
    "segment_length": 128,            # every rep is resampled to this many samples
    "edge_policy": "include",         # "include": first/last rep bounded by signal
                                      # start/end; "drop": valley-to-valley only
    "min_edge_fraction": 0.5,         # edge rep kept only if its span is at least
                                      # this fraction of the median rep span
}


def validate_rep_config(cfg: Dict[str, Any]) -> None:
    """Fail loudly on an inconsistent rep-counter configuration."""
    if cfg["fs_hz"] != DATASET_FS_HZ:
        raise ValueError(f"fs_hz={cfg['fs_hz']} but PTED is sampled at {DATASET_FS_HZ} Hz")
    nyq = cfg["fs_hz"] / 2.0
    if not (0.0 < cfg["lowpass_cutoff_hz"] < nyq):
        raise ValueError(f"lowpass_cutoff_hz must be in (0, {nyq}), got {cfg['lowpass_cutoff_hz']}")
    if cfg["filter_order"] < 1:
        raise ValueError("filter_order must be >= 1")
    if cfg["min_rep_period_s"] <= 0:
        raise ValueError("min_rep_period_s must be positive")
    if not (0.0 <= cfg["min_prominence_frac"] < 1.0):
        raise ValueError("min_prominence_frac must be in [0, 1)")
    if cfg["reference_channel"] is not None and cfg["reference_channel"] not in CHANNEL_NAMES:
        raise ValueError(f"reference_channel must be one of {CHANNEL_NAMES}")
    if cfg["channel_selection"] not in {"periodicity", "low_freq_energy"}:
        raise ValueError("channel_selection must be 'periodicity' or 'low_freq_energy'")
    if cfg["max_rep_period_s"] <= cfg["min_rep_period_s"]:
        raise ValueError("max_rep_period_s must exceed min_rep_period_s")
    if cfg["detrend_window_s"] is not None and cfg["detrend_window_s"] <= 0:
        raise ValueError("detrend_window_s must be None or positive")
    if cfg["segment_length"] < 8:
        raise ValueError("segment_length must be >= 8")
    if cfg["edge_policy"] not in {"include", "drop"}:
        raise ValueError("edge_policy must be 'include' or 'drop'")
    if not (0.0 <= cfg["min_edge_fraction"] <= 1.0):
        raise ValueError("min_edge_fraction must be in [0, 1]")


# --------------------------------------------------------------------------- #
# Data loading (same files and channel order as train_recognition.build)
# --------------------------------------------------------------------------- #

def load_recording(
    subject: str,
    exercise: str,
    session_file: str = "test.txt",
    data_path: Optional[Path] = None,
) -> np.ndarray:
    """Load one synchronised two-unit recording as a (T, 18) float32 array.

    Reads ``<subject>/<exercise>/u1/<session_file>`` and the same file under
    ``u2``, truncates to the common length and concatenates u1 then u2.
    """
    root = Path(data_path) if data_path is not None else default_data_path()
    if root is None or not root.is_dir():
        raise FileNotFoundError("PTED dataset folder not found; pass data_path")
    arrays = [read_unit_file(root / subject / exercise / u / session_file, RECOG_CONFIG) for u in RECOG_CONFIG["units"]]
    n = min(len(a) for a in arrays)
    data = np.concatenate([a[:n] for a in arrays], axis=1)
    if data.shape[1] != len(CHANNEL_NAMES):
        raise ValueError(f"expected {len(CHANNEL_NAMES)} channels, got {data.shape[1]}")
    return data.astype(np.float32)


# --------------------------------------------------------------------------- #
# Result container
# --------------------------------------------------------------------------- #

@dataclass
class RepResult:
    """Output of :meth:`RepCounter.process` for one recording."""

    count: int
    boundaries: List[Tuple[int, int]]          # inclusive (start, end) sample indices per rep
    segments: np.ndarray                       # (count, segment_length, C) resampled reps
    durations_s: np.ndarray                    # (count,) true duration of each rep
    reference_channel: int                     # index into CHANNEL_NAMES
    peaks: np.ndarray = field(repr=False)      # sample indices in the reference signal
    valleys: np.ndarray = field(repr=False)
    reference_signal: np.ndarray = field(repr=False)  # filtered z-scored reference (T,)

    @property
    def reference_channel_name(self) -> str:
        return CHANNEL_NAMES[self.reference_channel]


# --------------------------------------------------------------------------- #
# Counter
# --------------------------------------------------------------------------- #

class RepCounter:
    """Segment a continuous (T, 18) recording into repetitions.

    All parameters are taken from ``REP_CONFIG`` (optionally overridden with
    ``overrides``).  The resolved parameters, including the derived values in
    samples, are logged at construction so the sampling rate in use is
    always visible.
    """

    def __init__(self, overrides: Optional[Dict[str, Any]] = None, verbose: bool = True) -> None:
        cfg = copy.deepcopy(REP_CONFIG)
        if overrides:
            unknown = set(overrides) - set(cfg)
            if unknown:
                raise KeyError(f"unknown rep-counter parameters: {sorted(unknown)}")
            cfg.update(overrides)
        validate_rep_config(cfg)
        self.cfg = cfg
        self.fs = float(cfg["fs_hz"])
        self.min_distance_samples = max(1, int(round(cfg["min_rep_period_s"] * self.fs)))
        self._b, self._a = butter(cfg["filter_order"], cfg["lowpass_cutoff_hz"] / (self.fs / 2.0), btype="low")
        if verbose:
            LOG.info(
                "RepCounter resolved: fs=%.0f Hz, cutoff=%.2f Hz (Nyquist %.1f), min spacing=%.2f s = %d samples, "
                "prominence=%.2f x range, reference=%s, detrend=%s, segment_length=%d, edge_policy=%s",
                self.fs, cfg["lowpass_cutoff_hz"], self.fs / 2.0, cfg["min_rep_period_s"], self.min_distance_samples,
                cfg["min_prominence_frac"], cfg["reference_channel"] or f"auto/{cfg['channel_selection']}",
                cfg["detrend_window_s"], cfg["segment_length"], cfg["edge_policy"],
            )

    # ---- steps ---------------------------------------------------------- #

    def lowpass(self, data: np.ndarray) -> np.ndarray:
        """Zero-phase Butterworth low-pass along time (axis 0). Offline only."""
        pad = 3 * max(len(self._a), len(self._b))
        if len(data) <= pad:
            raise ValueError(f"recording too short to filter: {len(data)} samples")
        return filtfilt(self._b, self._a, data, axis=0).astype(np.float32)

    @staticmethod
    def zscore(data: np.ndarray) -> np.ndarray:
        """Per-channel standardisation so channel scores do not depend on units."""
        mean = data.mean(axis=0, keepdims=True)
        std = data.std(axis=0, keepdims=True) + 1e-8
        return ((data - mean) / std).astype(np.float32)

    @staticmethod
    def moving_mean_detrend(x: np.ndarray, window: int) -> np.ndarray:
        """Subtract a centred moving mean (removes slow drift / block offsets)."""
        window = max(1, min(int(window), len(x)))
        kernel = np.ones(window, dtype=np.float64) / window
        return (x - np.convolve(x, kernel, mode="same")).astype(np.float32)

    def periodicity_score(self, x: np.ndarray) -> float:
        """How periodic a 1-D signal is within [min_rep_period_s, max_rep_period_s].

        Normalised autocorrelation via FFT; the score is the largest rise of
        the ACF above its running minimum inside the lag window.  A periodic
        signal falls into a trough and climbs back near the rep period
        (score up to ~1.5); a drifting signal only decays (score ~0).
        """
        x = x.astype(np.float64) - float(x.mean())
        n = len(x)
        spectrum = np.fft.rfft(x, 2 * n)
        acf = np.fft.irfft(spectrum * np.conj(spectrum))[:n]
        acf /= acf[0] + 1e-12
        lo = int(self.cfg["min_rep_period_s"] * self.fs)
        hi = min(int(self.cfg["max_rep_period_s"] * self.fs), n - 1)
        if hi <= lo:
            return 0.0
        running_min = np.minimum.accumulate(acf)
        return float(np.max(acf[lo:hi] - running_min[lo:hi]))

    def select_reference_channel(self, z_filtered: np.ndarray) -> int:
        """Index of the channel to run peak detection on (labels never used).

        "periodicity": highest :meth:`periodicity_score` after removing a
        moving mean of ``max_rep_period_s`` so block-level offsets do not
        dominate the ACF.
        "low_freq_energy": variance of the low-passed z-scored channel, i.e.
        the fraction of energy below the cutoff.  Kept for the ablation only;
        it saturates near 1.0 and prefers drifting channels.
        """
        forced = self.cfg["reference_channel"]
        if forced is not None:
            return CHANNEL_NAMES.index(forced)
        if self.cfg["channel_selection"] == "low_freq_energy":
            return int(np.argmax(z_filtered.var(axis=0)))
        window = int(self.cfg["max_rep_period_s"] * self.fs)
        scores = [self.periodicity_score(self.moving_mean_detrend(z_filtered[:, c], window)) for c in range(z_filtered.shape[1])]
        return int(np.argmax(scores))

    def detect(self, signal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Peaks and valleys of a 1-D reference signal."""
        prominence = self.cfg["min_prominence_frac"] * float(np.ptp(signal))
        peaks, _ = find_peaks(signal, distance=self.min_distance_samples, prominence=prominence)
        valleys, _ = find_peaks(-signal, distance=self.min_distance_samples, prominence=prominence)
        return peaks, valleys

    def boundaries(self, peaks: np.ndarray, valleys: np.ndarray, length: int, signal: Optional[np.ndarray] = None) -> List[Tuple[int, int]]:
        """One repetition per peak.

        Inner boundaries: between two consecutive peaks the rep boundary is
        the sample where the reference signal is lowest.  When a prominent
        valley exists there this is that valley; when the subject simply
        rests on the baseline between reps (no prominent valley) it is the
        middle of that rest instead of, as before, the nearest prominent
        valley outside the pair, which made neighbouring reps share a span.
        ``signal`` is required for this; without it the old nearest-valley
        rule is used.

        Edge reps: a rep with no detected valley beyond it (first or last of
        the session) is bounded by the recording start/end when
        ``edge_policy`` is "include", provided its span is at least
        ``min_edge_fraction`` of the median inner span; with "drop" such
        reps are discarded (plain valley-to-valley behaviour, which
        under-counts by up to 2).
        """
        if len(peaks) == 0:
            return []
        bounds: List[Tuple[int, int]] = []
        edge_flags: List[bool] = []
        for i, p in enumerate(peaks):
            left = valleys[valleys < p]
            right = valleys[valleys > p]
            if signal is not None and i > 0:
                start = int(peaks[i - 1] + np.argmin(signal[peaks[i - 1] : p + 1]))
            else:
                start = int(left[-1]) if len(left) else 0
            if signal is not None and i < len(peaks) - 1:
                end = int(p + np.argmin(signal[p : peaks[i + 1] + 1]))
            else:
                end = int(right[0]) if len(right) else length - 1
            bounds.append((start, end))
            edge_flags.append(len(left) == 0 or len(right) == 0)
        if self.cfg["edge_policy"] == "drop":
            return [b for b, e in zip(bounds, edge_flags) if not e]
        inner = [e - s for (s, e), f in zip(bounds, edge_flags) if not f]
        if inner:
            min_span = self.cfg["min_edge_fraction"] * float(np.median(inner))
            bounds = [b for b, f in zip(bounds, edge_flags) if not f or (b[1] - b[0]) >= min_span]
        return bounds

    def resample_segment(self, data: np.ndarray, start: int, end: int) -> np.ndarray:
        """Linearly resample data[start:end+1] to ``segment_length`` samples."""
        seg = data[start : end + 1]
        L = self.cfg["segment_length"]
        if len(seg) < 2:
            return np.repeat(seg, L, axis=0)[:L]
        src = np.linspace(0.0, 1.0, len(seg))
        dst = np.linspace(0.0, 1.0, L)
        return np.stack([np.interp(dst, src, seg[:, c]) for c in range(seg.shape[1])], axis=1).astype(np.float32)

    # ---- public --------------------------------------------------------- #

    def process(self, data: np.ndarray) -> RepResult:
        """Run the full pipeline on one raw (T, 18) recording in sensor units."""
        data = np.asarray(data, dtype=np.float32)
        if data.ndim != 2 or data.shape[1] != len(CHANNEL_NAMES):
            raise ValueError(f"expected (T, {len(CHANNEL_NAMES)}) array, got {data.shape}")
        if not np.isfinite(data).all():
            raise ValueError("recording contains NaN or inf")
        z = self.zscore(data)
        z_filtered = self.lowpass(z)
        ch = self.select_reference_channel(z_filtered)
        ref = z_filtered[:, ch]
        if self.cfg["detrend_window_s"] is not None:
            ref = self.moving_mean_detrend(ref, int(self.cfg["detrend_window_s"] * self.fs))
        peaks, valleys = self.detect(ref)
        bounds = self.boundaries(peaks, valleys, len(ref), signal=ref)
        filtered_raw = self.lowpass(data)  # segments keep physical units (scaling is the model's job)
        segments = (
            np.stack([self.resample_segment(filtered_raw, s, e) for s, e in bounds])
            if bounds
            else np.empty((0, self.cfg["segment_length"], data.shape[1]), dtype=np.float32)
        )
        durations = np.asarray([(e - s + 1) / self.fs for s, e in bounds], dtype=np.float32)
        return RepResult(len(bounds), bounds, segments, durations, ch, peaks, valleys, ref)

    def count(self, data: np.ndarray) -> int:
        return self.process(data).count

    def plot(self, result: RepResult, save_path: Path, title: str = "") -> None:
        """Save a picture of the reference signal, peaks, valleys and rep spans."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        t = np.arange(len(result.reference_signal)) / self.fs
        fig, ax = plt.subplots(figsize=(14, 4))
        ax.plot(t, result.reference_signal, lw=1.0, label=f"filtered z-scored {result.reference_channel_name}")
        ax.plot(t[result.peaks], result.reference_signal[result.peaks], "v", ms=6, label="peaks")
        ax.plot(t[result.valleys], result.reference_signal[result.valleys], "^", ms=6, label="valleys")
        for s, e in result.boundaries:
            ax.axvspan(t[s], t[e], alpha=0.12)
        ax.set_xlabel("time (s)")
        ax.set_title(f"{title}  {result.count} reps".strip())
        ax.legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(save_path, dpi=130)
        plt.close(fig)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Count repetitions in PTED recordings.")
    p.add_argument("--data_path", type=Path, default=None)
    p.add_argument("--subject", default=None)
    p.add_argument("--exercise", default=None)
    p.add_argument("--session_file", default="test.txt", choices=sorted(PROTOCOL_REPS))
    p.add_argument("--all", action="store_true", help="Run every subject x exercise in the recognition scope.")
    p.add_argument("--plot", type=Path, default=None, help="Save a segmentation figure (single recording only).")
    p.add_argument("--reference_channel", default=None, help=f"Force one of {CHANNEL_NAMES}")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    overrides = {"reference_channel": args.reference_channel} if args.reference_channel else None
    rc = RepCounter(overrides)
    truth = PROTOCOL_REPS[args.session_file]
    if args.all:
        rows = []
        for s in ["s1", "s2", "s3", "s4", "s5"]:
            for e in RECOG_CONFIG["exercises"]:
                r = rc.process(load_recording(s, e, args.session_file, args.data_path))
                rows.append((s, e, r.count, r.reference_channel_name))
                LOG.info("%s/%s: %2d reps (truth %d) ref=%s", s, e, r.count, truth, r.reference_channel_name)
        err = np.array([abs(c - truth) for _, _, c, _ in rows])
        LOG.info("MAE=%.2f  within+/-1=%.0f%%  exact=%.0f%%", err.mean(), 100 * (err <= 1).mean(), 100 * (err == 0).mean())
        return
    if not (args.subject and args.exercise):
        p.error("--subject and --exercise are required unless --all is given")
    r = rc.process(load_recording(args.subject, args.exercise, args.session_file, args.data_path))
    print(json.dumps({
        "subject": args.subject, "exercise": args.exercise, "session_file": args.session_file,
        "count": r.count, "protocol_truth": truth, "reference_channel": r.reference_channel_name,
        "mean_rep_duration_s": float(r.durations_s.mean()) if r.count else None,
        "boundaries": r.boundaries,
    }, indent=2))
    if args.plot:
        rc.plot(r, args.plot, title=f"{args.subject}/{args.exercise}/{args.session_file}")
        LOG.info("figure saved to %s", args.plot)


if __name__ == "__main__":
    main()
