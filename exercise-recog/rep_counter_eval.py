#!/usr/bin/env python
"""Quantitative evaluation of ``rep_counter.py`` against PTED protocol rep counts.

Ground truth (Description.pdf): test.txt = 30 reps, template_session.txt = 9
reps, for every subject x exercise.  That gives 50 recordings with a known
count across all 5 subjects and the 5 exercises in scope.

Three things are reported, all written to ``outputs/rep_counter_eval.*``:

1. **Shipped defaults** (``REP_CONFIG``) on all 50 recordings: MAE,
   within-one-rep accuracy, exact-count accuracy, per-recording table, which
   reference channel was picked, and how many recordings raised.  Because
   the shipped numeric defaults were themselves chosen by step 3 on this
   dataset, this section is IN-SAMPLE; quote step 3 instead.
2. **Edge policy ablation**: the same with ``edge_policy="drop"`` to show
   the under-count a plain valley-to-valley scheme produces.
3. **Leakage-free parameter selection (LOSO)**: for each held-out subject the
   cutoff / minimum spacing / prominence are chosen on the other four
   subjects' 40 recordings by MAE, then applied once to the held-out 10.
   The pooled held-out error is the number to quote; the per-fold chosen
   parameters show how stable the choice is.

Usage::

    python rep_counter_eval.py [--data_path ...] [--no_grid]
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from rep_counter import PROTOCOL_REPS, REP_CONFIG, RepCounter, load_recording
from train_recognition import CONFIG as RECOG_CONFIG

LOG = logging.getLogger("smartrehab.repcounter.eval")
SUBJECTS = ["s1", "s2", "s3", "s4", "s5"]
EXERCISES = list(RECOG_CONFIG["exercises"])

GRID: Dict[str, List[Any]] = {
    "lowpass_cutoff_hz": [0.75, 1.0, 1.25, 1.5, 2.0],
    "min_rep_period_s": [1.0, 1.6, 2.0, 2.5, 3.0],
    "min_prominence_frac": [0.10, 0.15, 0.20, 0.30],
    "detrend_window_s": [None, 20.0],
}

Key = Tuple[str, str, str]  # (subject, exercise, session_file)


def load_all(data_path: Optional[Path]) -> Dict[Key, np.ndarray]:
    recs = {}
    for s in SUBJECTS:
        for e in EXERCISES:
            for f in PROTOCOL_REPS:
                recs[(s, e, f)] = load_recording(s, e, f, data_path)
    return recs


def count_all(rc: RepCounter, recs: Dict[Key, np.ndarray]) -> Tuple[Dict[Key, Optional[int]], Dict[Key, str], Dict[Key, str]]:
    """Counts, chosen reference channel and error text per recording."""
    counts, chans, errors = {}, {}, {}
    for k, data in recs.items():
        try:
            r = rc.process(data)
            counts[k], chans[k] = r.count, r.reference_channel_name
        except Exception as exc:  # counted and reported, never silently dropped
            counts[k], chans[k], errors[k] = None, "", f"{type(exc).__name__}: {exc}"
    return counts, chans, errors


def summarise(counts: Dict[Key, Optional[int]], keys: List[Key]) -> Dict[str, float]:
    err = np.array([abs(counts[k] - PROTOCOL_REPS[k[2]]) for k in keys if counts[k] is not None], dtype=float)
    n_fail = sum(counts[k] is None for k in keys)
    return {
        "n": len(keys),
        "n_exceptions": n_fail,
        "mae": float(err.mean()) if len(err) else float("nan"),
        "within_1": float((err <= 1).mean()) if len(err) else float("nan"),
        "exact": float((err == 0).mean()) if len(err) else float("nan"),
        "mean_signed_error": float(np.mean([counts[k] - PROTOCOL_REPS[k[2]] for k in keys if counts[k] is not None])),
    }


def pivot(counts: Dict[Key, Optional[int]], session_file: str) -> pd.DataFrame:
    return pd.DataFrame({e: [counts[(s, e, session_file)] for s in SUBJECTS] for e in EXERCISES}, index=SUBJECTS)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data_path", type=Path, default=None)
    p.add_argument("--no_grid", action="store_true", help="Skip the LOSO parameter selection.")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    pd.set_option("display.width", 200)

    recs = load_all(args.data_path)
    keys = list(recs)
    LOG.info("loaded %d recordings (%d subjects x %d exercises x %d session files)", len(recs), len(SUBJECTS), len(EXERCISES), len(PROTOCOL_REPS))
    report: Dict[str, Any] = {"protocol_reps": PROTOCOL_REPS, "n_recordings": len(recs)}
    table = pd.DataFrame([{"subject": s, "exercise": e, "session_file": f, "truth": PROTOCOL_REPS[f]} for s, e, f in keys])

    # ---- 1. prior defaults ---------------------------------------------- #
    rc = RepCounter()
    counts, chans, errors = count_all(rc, recs)
    table["count_default"] = [counts[k] for k in keys]
    table["ref_channel_default"] = [chans[k] for k in keys]
    report["default_config"] = rc.cfg
    report["default"] = {
        "all": summarise(counts, keys),
        **{f: summarise(counts, [k for k in keys if k[2] == f]) for f in PROTOCOL_REPS},
        "reference_channel_counts": pd.Series(list(chans.values())).value_counts().to_dict(),
        "exceptions": {"/".join(k): v for k, v in errors.items()},
    }
    LOG.info("=== shipped defaults (in-sample, see docstring) ===")
    for name, s in ((f, report["default"][f]) for f in ("all", *PROTOCOL_REPS)):
        LOG.info("%-21s MAE=%.2f  within+/-1=%.0f%%  exact=%.0f%%  signed=%+.2f  exceptions=%d", name, s["mae"], 100 * s["within_1"], 100 * s["exact"], s["mean_signed_error"], s["n_exceptions"])
    for f in PROTOCOL_REPS:
        LOG.info("%s (truth %d):\n%s", f, PROTOCOL_REPS[f], pivot(counts, f).to_string())
    LOG.info("reference channel picked: %s", report["default"]["reference_channel_counts"])

    # ---- 2. ablations ----------------------------------------------------- #
    for name, override in (("edge_policy_drop", {"edge_policy": "drop"}), ("channel_low_freq_energy", {"channel_selection": "low_freq_energy"})):
        c_abl, _, _ = count_all(RepCounter(override, verbose=False), recs)
        table[f"count_{name}"] = [c_abl[k] for k in keys]
        report[name] = summarise(c_abl, keys)
        s = report[name]
        LOG.info("=== ablation %s === MAE=%.2f within+/-1=%.0f%% exact=%.0f%% signed=%+.2f", name, s["mae"], 100 * s["within_1"], 100 * s["exact"], s["mean_signed_error"])

    # ---- 3. LOSO parameter selection on training subjects only ---------- #
    if not args.no_grid:
        combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
        LOG.info("grid: %d parameter combinations x %d recordings", len(combos), len(recs))
        t0 = time.perf_counter()
        grid_counts: List[Dict[Key, Optional[int]]] = []
        for c in combos:
            gc, _, _ = count_all(RepCounter(c, verbose=False), recs)
            grid_counts.append(gc)
        LOG.info("grid evaluated in %.1f s", time.perf_counter() - t0)

        def mae_on(gc: Dict[Key, Optional[int]], ks: List[Key]) -> float:
            e = [abs(gc[k] - PROTOCOL_REPS[k[2]]) if gc[k] is not None else 99 for k in ks]
            return float(np.mean(e))

        folds = []
        held_out_counts: Dict[Key, Optional[int]] = {}
        for test_subject in SUBJECTS:
            train_keys = [k for k in keys if k[0] != test_subject]
            test_keys = [k for k in keys if k[0] == test_subject]
            train_mae = [mae_on(gc, train_keys) for gc in grid_counts]
            best = int(np.argmin(train_mae))  # ties -> first in grid order (deterministic)
            for k in test_keys:
                held_out_counts[k] = grid_counts[best][k]
            fold = {"test_subject": test_subject, "chosen": combos[best], "train_mae": train_mae[best], **{f"held_out_{k}": v for k, v in summarise(grid_counts[best], test_keys).items()}}
            folds.append(fold)
            LOG.info("held-out %s: chosen %s  train MAE=%.2f  held-out MAE=%.2f within+/-1=%.0f%%", test_subject, combos[best], train_mae[best], fold["held_out_mae"], 100 * fold["held_out_within_1"])
        table["count_loso_selected"] = [held_out_counts[k] for k in keys]
        pooled = summarise(held_out_counts, keys)
        report["loso_parameter_selection"] = {"grid": GRID, "folds": folds, "pooled_held_out": pooled,
                                              **{f: summarise(held_out_counts, [k for k in keys if k[2] == f]) for f in PROTOCOL_REPS}}
        LOG.info("=== LOSO-selected parameters, pooled held-out === MAE=%.2f within+/-1=%.0f%% exact=%.0f%% signed=%+.2f", pooled["mae"], 100 * pooled["within_1"], 100 * pooled["exact"], pooled["mean_signed_error"])
        for f in PROTOCOL_REPS:
            LOG.info("%s held-out (truth %d):\n%s", f, PROTOCOL_REPS[f], pivot(held_out_counts, f).to_string())

    table.to_csv(out_dir / "rep_counter_eval.csv", index=False)
    with (out_dir / "rep_counter_eval.json").open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)
    LOG.info("written %s and %s", out_dir / "rep_counter_eval.csv", out_dir / "rep_counter_eval.json")


if __name__ == "__main__":
    main()
