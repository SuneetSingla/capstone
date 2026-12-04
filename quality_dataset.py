#!/usr/bin/env python
"""Deterministic execution-quality dataset builder for SmartRehab (PTED, 25 Hz).

Every PTED ``test.txt`` session has a fixed three-block structure (Yurtman &
Barshan 2014, CMPB; Description.pdf): 10 repetitions performed correctly, an
idle gap, 10 repetitions performed too fast (error type 1), an idle gap, and
10 repetitions with low amplitude (error type 2).  ``template_times.txt``
confirms the order for every recording: the selected template of type 1, 2
and 3 always appears in that time order and the type-2 template is the
shortest.  Execution-type labels are therefore DETERMINISTIC by time block::

    block 1 -> 0 "correct"    block 2 -> 1 "fast"    block 3 -> 2 "low_amp"

This script never infers a label from the signal shape.  It only has to find
the two idle gaps, and refuses to guess when it cannot find exactly two.

Pipeline per (subject, exercise):

    1. load u1+u2 test.txt -> (T, 18), same loader as the recognition model
    2. activity envelope: every channel is z-scored and low-passed with the
       rep counter's filter, a rolling standard deviation over
       ``activity_window_s`` is taken per accelerometer/gyroscope channel, and
       the MEDIAN over those channels is the envelope.  The rolling std
       cancels posture offsets (an idle subject in any pose reads ~0); the
       median ignores a few channels that stay active while the subject
       waits (magnetometer channels drift and are excluded).
    3. idle = envelope below ``idle_threshold_frac`` x its 95th percentile.
       Candidate gaps are interior idle runs of at least ``min_gap_s``.  The
       protocol says there are exactly two gaps, so: exactly two candidates
       -> accept; more than two -> accept the two longest only if the second
       longest is at least ``gap_dominance`` times the third longest,
       otherwise refuse; fewer than two -> refuse.  Refusing means log, skip,
       count; the script never guesses.
    4. block edges are placed at the MIDDLE of each gap, so a rep near a
       block edge is never cut by threshold jitter; leading/trailing idle is
       trimmed.  Blocks shorter than ``min_block_s`` cause a refusal.
    5. cross-check the block edges against the paper's timing prior (about
       0-100 s / 100-160 s / 160-end) and flag, never cut
    6. segment each block into reps with ``rep_counter.RepCounter`` and give
       every rep the block's label; flag blocks with <7 or >13 reps as suspect
       (kept, marked, so they can be excluded downstream)

Rule provenance: the envelope/gap rule was chosen by two protocol-derived
sanity criteria only, the number of sessions that split into exactly three
blocks and the fraction of blocks holding a plausible 7..13 reps.  No
downstream model metric was involved.  The variants tried are listed in
``meta.json["rule_selection_note"]``.

Validation on the template sessions: they contain the same three types in
the same order (three reps each) but with NO block-level idle gaps, only the
ordinary rest between reps, so an idle split cannot be run on them.  What
they do validate is the ordering assumption the test-session labels rest on:
``template_times.txt`` gives the typed template intervals, and with the
session segmented into its nine reps by the same RepCounter, the type-k
template must land on reps 3k-2..3k.  The agreement is reported on sessions
where the counter finds exactly nine reps (otherwise the check is
undetermined by segmentation, not by labelling), along with the plain time
order of the typed intervals and the duration signature of each type.
The three typed template reps per recording are also exported
(``*_template.npy``) for the DTW baseline; they are not for training.

Outputs (``arrays/quality/``)::

    X_quality.npy        (n, 128, 18) float32  low-passed, resampled reps (raw units)
    y_quality.npy        (n,) int64  0 correct / 1 fast / 2 low_amp
    groups.npy           (n,) str    subject
    exercise_id.npy      (n,) int64  index into CONFIG["exercises"]
    rep_duration_s.npy   (n,) float32
    suspect.npy          (n,) bool   rep belongs to a block with an implausible count
    rep_meta.csv         one row per rep (subject, exercise, block, label, times, ...)
    X_template.npy / y_template.npy / groups_template.npy / exercise_template.npy
    meta.json            class balance, reps-per-block table, suspect list,
                         skipped recordings, template validation agreement, config
    figures/<s>_<e>.png  envelope, gaps, blocks and rep boundaries (diagnostic)

Usage::

    python quality_dataset.py [--data_path ...] [--output_dir arrays/quality] [--no_figures]
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from rep_counter import CHANNEL_NAMES, REP_CONFIG, RepCounter, RepResult, load_recording
from train_recognition import CONFIG as RECOG_CONFIG, DATASET_FS_HZ, default_data_path

LOG = logging.getLogger("smartrehab.quality.dataset")

SUBJECTS: List[str] = ["s1", "s2", "s3", "s4", "s5"]
EXERCISES: List[str] = list(RECOG_CONFIG["exercises"])
QUALITY_LABELS: List[str] = ["correct", "fast", "low_amp"]

# --------------------------------------------------------------------------- #
# Single source of truth for the labeller.  Values are physical units.
# --------------------------------------------------------------------------- #
QUALITY_CONFIG: Dict[str, Any] = {
    "fs_hz": 25,                       # must equal DATASET_FS_HZ
    "activity_window_s": 6.0,          # rolling-std window of the activity envelope
    "envelope_channels": "acc_gyr",    # channels aggregated into the envelope
    "envelope_aggregate": "median",    # median over channels (robust to a few active ones)
    "idle_threshold_frac": 0.30,       # idle if envelope < frac x 95th percentile
    "min_gap_s": 3.0,                  # shortest idle run considered a candidate gap
    "gap_dominance": 2.0,              # 2nd longest gap must be >= this x 3rd longest
    "min_block_s": 15.0,               # a block shorter than this -> refuse the recording
    "expected_blocks": 3,
    "expected_reps_per_block": 10,
    "suspect_min_reps": 7,
    "suspect_max_reps": 13,
    "timing_prior_s": [100.0, 160.0],  # paper: block edges near 100 s and 160 s
    "timing_prior_tolerance_s": 45.0,  # flag (never cut) if an edge is further than this
    "segment_length": REP_CONFIG["segment_length"],  # 128, same as the recognition window
    "labels": QUALITY_LABELS,
    "template_expected_reps_per_block": 3,
}


def validate_quality_config(cfg: Dict[str, Any]) -> None:
    if cfg["fs_hz"] != DATASET_FS_HZ:
        raise ValueError(f"fs_hz={cfg['fs_hz']} but PTED is {DATASET_FS_HZ} Hz")
    if not (0.0 < cfg["idle_threshold_frac"] < 1.0):
        raise ValueError("idle_threshold_frac must be in (0, 1)")
    if cfg["min_gap_s"] <= 0 or cfg["min_block_s"] <= 0 or cfg["activity_window_s"] <= 0:
        raise ValueError("durations must be positive")
    if cfg["gap_dominance"] < 1.0:
        raise ValueError("gap_dominance must be >= 1")
    if cfg["envelope_channels"] not in {"acc_gyr", "all"} or cfg["envelope_aggregate"] not in {"median", "rms"}:
        raise ValueError("unknown envelope option")
    if cfg["expected_blocks"] != len(cfg["labels"]):
        raise ValueError("one label per block is required")
    if cfg["segment_length"] != REP_CONFIG["segment_length"]:
        raise ValueError("segment_length must match rep_counter.REP_CONFIG")


# --------------------------------------------------------------------------- #
# Idle-gap detection
# --------------------------------------------------------------------------- #

def rolling_std(x: np.ndarray, window: int) -> np.ndarray:
    """Centred rolling standard deviation via two moving means."""
    k = np.ones(window) / window
    m = np.convolve(x, k, mode="same")
    m2 = np.convolve(x * x, k, mode="same")
    return np.sqrt(np.clip(m2 - m * m, 0.0, None))


def activity_envelope(data: np.ndarray, rc: RepCounter, cfg: Dict[str, Any]) -> np.ndarray:
    """Unit-free activity level per sample, (T,).

    z-score each channel, low-pass with the rep counter's filter, rolling std
    per channel over ``activity_window_s``, then the median (or RMS) over the
    accelerometer and gyroscope channels (magnetometer excluded by default).
    """
    zf = rc.lowpass(rc.zscore(data)).astype(np.float64)
    if cfg["envelope_channels"] == "acc_gyr":
        idx = [i for i, n in enumerate(CHANNEL_NAMES) if "mag" not in n]
    else:
        idx = list(range(zf.shape[1]))
    w = max(1, int(round(cfg["activity_window_s"] * cfg["fs_hz"])))
    per = np.stack([rolling_std(zf[:, c], w) for c in idx], axis=1)
    if cfg["envelope_aggregate"] == "median":
        return np.median(per, axis=1)
    return np.sqrt((per ** 2).mean(axis=1))


def runs_of(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Contiguous True runs as inclusive-exclusive (start, end) pairs."""
    if mask.size == 0:
        return []
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(edges[i]), int(edges[i + 1])) for i in range(0, len(edges), 2)]


@dataclass
class SplitResult:
    blocks: List[Tuple[int, int]]      # blocks, (start, end) exclusive; empty when refused
    gaps: List[Tuple[int, int]]        # the two accepted idle gaps (or all candidates when refused)
    envelope: np.ndarray
    threshold: float
    prior_flags: List[str]
    refusal: str                       # "" when accepted, else why the recording was refused


def split_into_blocks(data: np.ndarray, rc: RepCounter, cfg: Dict[str, Any]) -> SplitResult:
    """Find the three blocks separated by the two idle gaps.  Never guesses."""
    fs = cfg["fs_hz"]
    env = activity_envelope(data, rc, cfg)
    thr = cfg["idle_threshold_frac"] * float(np.percentile(env, 95))
    idle = env < thr
    T = len(env)
    min_gap = int(cfg["min_gap_s"] * fs)
    # Interior idle runs long enough to be candidate gaps (leading/trailing idle is not a gap).
    cands = [(s, e) for s, e in runs_of(idle) if e - s >= min_gap and s > 0 and e < T]
    lens = sorted((e - s for s, e in cands), reverse=True)
    if len(cands) < 2:
        return SplitResult([], cands, env, thr, [], f"{len(cands)} candidate gap(s) >= {cfg['min_gap_s']} s")
    if len(cands) > 2 and lens[1] < cfg["gap_dominance"] * lens[2]:
        return SplitResult([], cands, env, thr, [], f"{len(cands)} candidate gaps without a dominant pair (lengths {[round(l / fs, 1) for l in lens[:3]]} s)")
    gaps = sorted(sorted(cands, key=lambda g: g[1] - g[0], reverse=True)[:2])
    active = ~idle
    first_active = int(np.argmax(active))
    last_active = T - int(np.argmax(active[::-1]))
    mids = [(g[0] + g[1]) // 2 for g in gaps]
    coarse = [(first_active, mids[0]), (mids[0], mids[1]), (mids[1], last_active)]
    # Assignment uses the gap midpoints (robust to threshold jitter); the
    # block handed to the rep counter is then shrunk to its active extent so
    # the first/last rep of a block does not absorb a long stretch of idle.
    blocks = []
    for a, b in coarse:
        act_idx = np.flatnonzero(active[a:b])
        if len(act_idx) == 0:
            return SplitResult([], gaps, env, thr, [], "an empty block")
        blocks.append((a + int(act_idx[0]), a + int(act_idx[-1]) + 1))
    if any(b - a < cfg["min_block_s"] * fs for a, b in blocks):
        return SplitResult([], gaps, env, thr, [], f"a block shorter than {cfg['min_block_s']} s")
    flags = []
    for i, prior in enumerate(cfg["timing_prior_s"]):
        edge_s = blocks[i][1] / fs
        if abs(edge_s - prior) > cfg["timing_prior_tolerance_s"]:
            flags.append(f"block{i + 1}_end={edge_s:.0f}s vs prior {prior:.0f}s")
    return SplitResult(blocks, gaps, env, thr, flags, "")


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #

@dataclass
class RepRow:
    subject: str
    exercise: str
    exercise_id: int
    block: int
    label: int
    rep_in_block: int
    start: int
    end: int
    duration_s: float
    suspect: bool
    reference_channel: str


def segment_block(rc: RepCounter, data: np.ndarray, start: int, end: int) -> RepResult:
    return rc.process(data[start:end])


def build_test_sessions(rc: RepCounter, cfg: Dict[str, Any], data_path: Optional[Path], fig_dir: Optional[Path]) -> Tuple[List[np.ndarray], List[RepRow], Dict[str, Any]]:
    """Label every test.txt rep by its time block.  Returns segments, rows, report."""
    segments: List[np.ndarray] = []
    rows: List[RepRow] = []
    reps_per_block: Dict[str, List[int]] = {}
    skipped: Dict[str, str] = {}
    suspect_blocks: List[str] = []
    prior_flags: Dict[str, List[str]] = {}
    for s in SUBJECTS:
        for ei, e in enumerate(EXERCISES):
            key = f"{s}/{e}"
            data = load_recording(s, e, "test.txt", data_path)
            split = split_into_blocks(data, rc, cfg)
            if split.refusal:
                skipped[key] = f"{split.refusal}; candidate gaps (s): {[(round(a / cfg['fs_hz'], 1), round(b / cfg['fs_hz'], 1)) for a, b in split.gaps]}"
                LOG.warning("SKIP %s: %s", key, skipped[key])
                if fig_dir is not None:
                    plot_recording(fig_dir / f"{s}_{e}_SKIPPED.png", data, split, [], cfg, f"{key} test.txt SKIPPED")
                continue
            if split.prior_flags:
                prior_flags[key] = split.prior_flags
                LOG.warning("timing prior mismatch %s: %s (kept; prior is a sanity guard only)", key, split.prior_flags)
            results: List[RepResult] = []
            counts = []
            for b, (bs, be) in enumerate(split.blocks):
                r = segment_block(rc, data, bs, be)
                results.append(r)
                counts.append(r.count)
                suspect = not (cfg["suspect_min_reps"] <= r.count <= cfg["suspect_max_reps"])
                if suspect:
                    suspect_blocks.append(f"{key}/block{b + 1}:{r.count}")
                for i, ((rs, re), dur) in enumerate(zip(r.boundaries, r.durations_s)):
                    segments.append(r.segments[i])
                    rows.append(RepRow(s, e, ei, b + 1, b, i, bs + rs, bs + re, float(dur), suspect, r.reference_channel_name))
            reps_per_block[key] = counts
            LOG.info("%s: blocks %s s  reps/block %s%s", key, [(round(a / cfg["fs_hz"]), round(b / cfg["fs_hz"])) for a, b in split.blocks], counts, "  SUSPECT" if any(not (cfg["suspect_min_reps"] <= c <= cfg["suspect_max_reps"]) for c in counts) else "")
            if fig_dir is not None:
                plot_recording(fig_dir / f"{s}_{e}.png", data, split, results, cfg, f"{key} test.txt  reps/block={counts}")
    report = {"reps_per_block": reps_per_block, "skipped": skipped, "n_skipped": len(skipped), "suspect_blocks": suspect_blocks, "timing_prior_flags": prior_flags}
    return segments, rows, report


def read_template_times(path: Path) -> List[Tuple[int, int, int]]:
    """(type, start, end) sample indices, 0-based inclusive, from template_times.txt."""
    df = pd.read_csv(path, sep=";")
    out = []
    for _, r in df.iterrows():
        t = int(r["execution type"])
        start = int(round(float(r["start"]))) - 1   # file indices are 1-based (Description.pdf)
        end = int(round(float(r["end"]))) - 1
        out.append((t, start, end))
    return out


def build_templates(rc: RepCounter, cfg: Dict[str, Any], data_path: Optional[Path]) -> Tuple[List[np.ndarray], List[Dict[str, Any]], Dict[str, Any]]:
    """Export the typed template reps and validate the ordering assumption.

    Template sessions have no block-level idle gaps, so the idle split is not
    applicable.  Instead each session is segmented into reps by the same
    RepCounter and, where exactly nine reps are found, the type-k template
    interval must fall on reps 3k-2..3k.  Sessions with a different count are
    reported as undetermined (a segmentation miss, not a label error).
    """
    root = Path(data_path) if data_path is not None else default_data_path()
    segments, rows = [], []
    agreement: List[bool] = []
    order_ok: List[bool] = []
    per_recording: Dict[str, Any] = {}
    counts: Dict[str, int] = {}
    n_per_rep = cfg["template_expected_reps_per_block"]
    for s in SUBJECTS:
        for ei, e in enumerate(EXERCISES):
            key = f"{s}/{e}"
            data = load_recording(s, e, "template_session.txt", data_path)
            times = read_template_times(root / s / e / "template_times.txt")
            filtered = rc.lowpass(data)
            for t, start, end in times:
                segments.append(rc.resample_segment(filtered, start, end))
                rows.append({"subject": s, "exercise": e, "exercise_id": ei, "type": t, "label": t - 1, "start": start, "end": end, "duration_s": (end - start + 1) / cfg["fs_hz"]})
            starts = [st for _, st, _ in sorted(times)]
            order_ok.append(starts == sorted(starts))       # type 1 before 2 before 3 in time
            r = rc.process(data)
            counts[key] = r.count
            rec: Dict[str, Any] = {"n_reps_found": r.count, "types_in_time_order": order_ok[-1]}
            if r.count == n_per_rep * cfg["expected_blocks"]:
                ok = []
                for t, start, end in times:
                    mid = (start + end) // 2
                    rep = next((i for i, (a, b) in enumerate(r.boundaries) if a <= mid <= b), None)
                    pred = None if rep is None else rep // n_per_rep
                    ok.append(pred == t - 1)
                    rec[f"type{t}_on_rep"] = None if rep is None else rep + 1
                agreement.extend(ok)
                rec["all_types_on_expected_reps"] = all(ok)
            else:
                rec["all_types_on_expected_reps"] = "undetermined (rep count != 9)"
            per_recording[key] = rec
    n_det = sum(1 for r in per_recording.values() if r["all_types_on_expected_reps"] in (True, False))
    report = {
        "n_template_reps": len(segments),
        "types_in_time_order_all_sessions": bool(all(order_ok)),
        "rep_counts": counts,
        "n_sessions_with_9_reps": n_det,
        "n_sessions_undetermined": len(per_recording) - n_det,
        "n_templates_checked": len(agreement),
        "order_agreement": float(np.mean(agreement)) if agreement else float("nan"),
        "sessions_disagreeing": [k for k, r in per_recording.items() if r["all_types_on_expected_reps"] is False],
        "per_recording": per_recording,
    }
    return segments, rows, report


# --------------------------------------------------------------------------- #
# Diagnostics figure
# --------------------------------------------------------------------------- #

def plot_recording(path: Path, data: np.ndarray, split: SplitResult, results: List[RepResult], cfg: Dict[str, Any], title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fs = cfg["fs_hz"]
    t = np.arange(len(data)) / fs
    fig, axes = plt.subplots(2, 1, figsize=(15, 6), sharex=True)
    axes[0].plot(t, split.envelope, lw=0.9, label="activity envelope")
    axes[0].axhline(split.threshold, color="gray", ls="--", lw=0.8, label="idle threshold")
    for a, b in split.gaps:
        axes[0].axvspan(a / fs, b / fs, color="red", alpha=0.15)
    for i, (a, b) in enumerate(split.blocks):
        axes[0].axvspan(a / fs, b / fs, color=["green", "orange", "purple"][i % 3], alpha=0.10)
        axes[0].text((a + b) / 2 / fs, split.envelope.max() * 0.9, QUALITY_LABELS[i] if i < 3 else f"block{i + 1}", ha="center")
    axes[0].legend(loc="upper right")
    axes[0].set_title(title)
    for i, ((a, b), r) in enumerate(zip(split.blocks, results)):
        tb = t[a:b]
        axes[1].plot(tb, r.reference_signal, lw=0.9, color=["green", "orange", "purple"][i % 3], label=f"block{i + 1} ref={r.reference_channel_name}")
        axes[1].plot(tb[r.peaks], r.reference_signal[r.peaks], "kv", ms=4)
        for rs, re in r.boundaries:
            axes[1].axvline(tb[rs], color="gray", lw=0.4)
    axes[1].set_xlabel("time (s)")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data_path", type=Path, default=None)
    p.add_argument("--output_dir", type=Path, default=Path("arrays") / "quality")
    p.add_argument("--no_figures", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = copy.deepcopy(QUALITY_CONFIG)
    validate_quality_config(cfg)
    rc = RepCounter()  # shipped rep-counter defaults; logs its resolved parameters
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = None if args.no_figures else out / "figures"

    LOG.info("=== test.txt sessions: deterministic block labels ===")
    segs, rows, test_report = build_test_sessions(rc, cfg, args.data_path, fig_dir)
    X = np.stack(segs).astype(np.float32) if segs else np.empty((0, cfg["segment_length"], 18), np.float32)
    df = pd.DataFrame([r.__dict__ for r in rows])
    np.save(out / "X_quality.npy", X)
    np.save(out / "y_quality.npy", df["label"].to_numpy(np.int64))
    np.save(out / "groups.npy", df["subject"].to_numpy(str))
    np.save(out / "exercise_id.npy", df["exercise_id"].to_numpy(np.int64))
    np.save(out / "rep_duration_s.npy", df["duration_s"].to_numpy(np.float32))
    np.save(out / "suspect.npy", df["suspect"].to_numpy(bool))
    df.to_csv(out / "rep_meta.csv", index=False)

    LOG.info("=== template sessions: typed ground truth + labeller validation ===")
    tsegs, trows, template_report = build_templates(rc, cfg, args.data_path)
    tdf = pd.DataFrame(trows)
    np.save(out / "X_template.npy", np.stack(tsegs).astype(np.float32))
    np.save(out / "y_template.npy", tdf["label"].to_numpy(np.int64))
    np.save(out / "groups_template.npy", tdf["subject"].to_numpy(str))
    np.save(out / "exercise_template.npy", tdf["exercise_id"].to_numpy(np.int64))
    tdf.to_csv(out / "template_meta.csv", index=False)

    # ---- reports ---------------------------------------------------------- #
    balance_per_exercise = {e: {QUALITY_LABELS[l]: int(((df.exercise == e) & (df.label == l)).sum()) for l in range(3)} for e in EXERCISES}
    balance_total = {QUALITY_LABELS[l]: int((df.label == l).sum()) for l in range(3)}
    rpb = pd.DataFrame.from_dict(test_report["reps_per_block"], orient="index", columns=["correct", "fast", "low_amp"])
    LOG.info("reps per block (expected ~%d each):\n%s", cfg["expected_reps_per_block"], rpb.to_string())
    LOG.info("skipped recordings: %d %s", test_report["n_skipped"], test_report["skipped"])
    LOG.info("suspect blocks (<%d or >%d reps): %d %s", cfg["suspect_min_reps"], cfg["suspect_max_reps"], len(test_report["suspect_blocks"]), test_report["suspect_blocks"])
    off_count = [f"{k}/{QUALITY_LABELS[i]}:{c}" for k, counts in test_report["reps_per_block"].items() for i, c in enumerate(counts) if c != cfg["expected_reps_per_block"]]
    test_report["off_count_blocks"] = off_count
    LOG.info("blocks whose count is not exactly %d (kept, not suspect): %d of %d %s", cfg["expected_reps_per_block"], len(off_count), 3 * len(test_report["reps_per_block"]), off_count)
    LOG.info("timing-prior flags: %s", test_report["timing_prior_flags"] or "none")
    LOG.info("class balance total: %s", balance_total)
    for e in EXERCISES:
        LOG.info("class balance %s: %s", e, balance_per_exercise[e])
    LOG.info("suspect reps: %d of %d", int(df.suspect.sum()), len(df))
    tr = template_report
    LOG.info("template validation: typed intervals in time order (1<2<3) in all 25 sessions: %s", tr["types_in_time_order_all_sessions"])
    LOG.info("template validation: rep counts on template sessions (expected 9): %s", list(tr["rep_counts"].values()))
    LOG.info("template validation: on the %d sessions with exactly 9 reps, type-k template lands on reps 3k-2..3k for %d / %d templates (%.1f%%); disagreeing sessions: %s; %d sessions undetermined by segmentation",
             tr["n_sessions_with_9_reps"], int(round(tr["order_agreement"] * tr["n_templates_checked"])), tr["n_templates_checked"], 100 * tr["order_agreement"], tr["sessions_disagreeing"] or "none", tr["n_sessions_undetermined"])
    tdur = tdf.groupby("label").duration_s.describe()[["mean", "std", "min", "max"]]
    tdur.index = [QUALITY_LABELS[i] for i in tdur.index]
    LOG.info("typed TEMPLATE rep duration by type (s):\n%s", tdur.round(2).to_string())
    dur = df.groupby("label").duration_s.describe()[["mean", "std", "min", "max"]]
    dur.index = [QUALITY_LABELS[i] for i in dur.index]
    LOG.info("block-labelled TEST rep duration by label (s):\n%s", dur.round(2).to_string())

    meta = {
        "config": cfg,
        "rep_counter_config": rc.cfg,
        "X_quality_shape": list(X.shape),
        "class_balance_total": balance_total,
        "class_balance_per_exercise": balance_per_exercise,
        "reps_per_block": test_report["reps_per_block"],
        "skipped_recordings": test_report["skipped"],
        "n_skipped": test_report["n_skipped"],
        "suspect_blocks": test_report["suspect_blocks"],
        "off_count_blocks": test_report["off_count_blocks"],
        "n_suspect_reps": int(df.suspect.sum()),
        "timing_prior_flags": test_report["timing_prior_flags"],
        "duration_by_label_s": {k: {c: float(v) for c, v in row.items()} for k, row in dur.iterrows()},
        "template_duration_by_type_s": {k: {c: float(v) for c, v in row.items()} for k, row in tdur.iterrows()},
        "template": template_report,
        "rule_selection_note": (
            "Envelope/gap rule chosen on 2026-09-24 by two protocol-derived criteria only: sessions splitting into "
            "exactly 3 blocks and blocks holding 7..13 reps. Variants tried: first-difference RMS envelope (1/25), "
            "low-passed rolling-std RMS over 18 channels (20-23/25), over acc+gyr (23/25), single reference channel (24/25 "
            "but inconsistent), median over acc+gyr (24/25, chosen); thresholds 0.1-0.3 x p95; Otsu on log envelope (0-16/25); "
            "min gap 3/4/6 s; windows 3/6/8/10 s. No downstream model metric was used."
        ),
        "label_names": QUALITY_LABELS,
        "exercises": EXERCISES,
    }
    with (out / "meta.json").open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, default=str)
    LOG.info("written %s (X_quality %s, X_template %s)", out.resolve(), X.shape, np.stack(tsegs).shape)


if __name__ == "__main__":
    main()
