#!/usr/bin/env python
"""Aggregate several LOSO runs into one comparison table, grouped by norm.

Usage::

    python compare_runs.py outputs/deeptcn_mlp_*

Reads ``results/results.json`` of every run directory given and prints

1. one row per run (mean over the 5 folds, std over folds with ddof=0), and
2. one row per norm setting: mean and std of the *per-seed means* (std over
   seeds, ddof=0), the number of seeds, and the min/max seed mean.

The second table is the number to quote. With 5 subjects and a handful of
seeds it is only honest to report it as roughly "mean +/- std over N seeds",
rounded to one decimal in percent; the script prints exactly that string.

Writes ``outputs/norm_comparison_runs.csv`` and ``outputs/norm_comparison.csv``.
Nothing here is hard-coded; it was used to set ``CONFIG["norm"]`` in
train_recognition.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

METRICS = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]


def main(run_dirs: list[str]) -> None:
    rows = []
    for run in run_dirs:
        path = Path(run) / "results" / "results.json"
        if not path.is_file():
            continue
        res = json.loads(path.read_text(encoding="utf-8"))
        row = {"run": res["run_name"], "norm": res["config"]["norm"], "seed": res["config"]["seed"], "augment": res["config"]["augment"]}
        for m in METRICS:
            row[f"{m}_mean"] = res["summary"][m]["mean"]
            row[f"{m}_fold_std"] = res["summary"][m]["std"]
        row["per_fold_accuracy"] = " ".join(f"{f['accuracy']:.3f}" for f in res["folds"])
        rows.append(row)
    if not rows:
        sys.exit("no results.json found in the given directories")
    runs = pd.DataFrame(rows).sort_values(["norm", "seed"])
    pd.set_option("display.width", 250)
    print("=== per run (mean over 5 LOSO folds) ===")
    print(runs.to_string(index=False))

    agg_rows = []
    for norm, g in runs.groupby("norm"):
        r = {"norm": norm, "n_seeds": len(g), "seeds": " ".join(map(str, g.seed.tolist()))}
        for m in METRICS:
            r[f"{m}_mean"] = g[f"{m}_mean"].mean()
            r[f"{m}_seed_std"] = g[f"{m}_mean"].std(ddof=0)
            r[f"{m}_min"] = g[f"{m}_mean"].min()
            r[f"{m}_max"] = g[f"{m}_mean"].max()
        agg_rows.append(r)
    agg = pd.DataFrame(agg_rows)
    print("\n=== per norm (mean and std of per-seed means; std over seeds, ddof=0) ===")
    print(agg.to_string(index=False))
    print("\n=== how to quote it ===")
    for _, r in agg.iterrows():
        print(
            f"{r['norm']:>6}: accuracy ~{100 * r['accuracy_mean']:.1f}% +/- {100 * r['accuracy_seed_std']:.1f} "
            f"(range {100 * r['accuracy_min']:.1f}..{100 * r['accuracy_max']:.1f}), "
            f"macro-F1 ~{100 * r['macro_f1_mean']:.1f}% +/- {100 * r['macro_f1_seed_std']:.1f}, "
            f"over {int(r['n_seeds'])} seeds x 5 LOSO folds"
        )
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    runs.to_csv(out_dir / "norm_comparison_runs.csv", index=False)
    agg.to_csv(out_dir / "norm_comparison.csv", index=False)
    print(f"\nwritten {out_dir / 'norm_comparison_runs.csv'} and {out_dir / 'norm_comparison.csv'}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
