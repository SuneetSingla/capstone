#!/usr/bin/env python
"""Mandatory baselines for the execution-quality task, same LOSO protocol as train_quality.py.

Both baselines classify one repetition as correct / fast / low_amp and are
evaluated with subject-level leave-one-subject-out over s1..s5 on exactly the
reps that ``train_quality.py`` uses (same verified contamination drops, same
suspect handling: fit on non-suspect reps of the training subjects, evaluate
the held-out subject on all reps and on non-suspect reps).

1. THRESHOLD baseline (rep statistics).  Two variants:
   * ``threshold_2feat``: multinomial logistic regression on
     [log rep duration, log accelerometer range] only.  Exercise-agnostic.
   * ``threshold_feat_exercise``: the same plus log gyroscope range and a
     one-hot of the exercise (the conditioning the TCN gets).
   Features are standardised and the model fitted on the four training
   subjects only (no early stopping is needed, so the validation subject is
   part of the fit).  Deterministic; the seed axis is degenerate (std 0).

2. DTW-TO-TEMPLATE baseline (the published method, Yurtman & Barshan 2014):
   each raw-length, low-passed, per-fold-standardised rep is compared by
   multivariate dynamic time warping (18 channels, Euclidean local cost,
   accumulated cost divided by n + m) to typed template reps and takes the
   type of the nearest template.  Two variants:
   * ``dtw_subject_templates``: the held-out subject's OWN three typed
     templates for the exercise (from template_session.txt).  This is the
     published, subject-calibrated protocol; it is NOT subject-independent
     because it uses the test subject's template session.  Falls back to the
     training subjects' templates if a subject/exercise template is missing.
   * ``dtw_loso_templates``: only the four TRAINING subjects' typed templates
     for that exercise (12 templates, 1-NN).  Subject-independent, comparable
     to the TCN protocol.
   No DTW parameter is tuned; there is no band and no normalisation choice
   made on test data.

DTW is run on raw-length reps (not on the 128-sample resampled segments),
because resampling to a fixed length removes the duration cue that
distinguishes the "fast" type.

Outputs under ``outputs/quality/baselines/results/``: results.json (all
baselines, per fold, per class, per exercise, mean/std over the seed axis),
results.csv, predictions_<baseline>.csv and confusion_<baseline>.csv.

Usage::

    python baselines_quality.py [--arrays_dir arrays/quality] [--output_dir outputs/quality/baselines]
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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from rep_counter import CHANNEL_NAMES, RepCounter, load_recording
from train_quality import CONFIG as TQ_CONFIG, QUALITY_LABELS, cm_frame, load_quality_arrays, mean_std, metrics
from train_recognition import assert_disjoint_subjects, environment_info, loso_folds

LOG = logging.getLogger("smartrehab.quality.baselines")

BASELINE_CONFIG: Dict[str, Any] = {
    "arrays_dir": TQ_CONFIG["arrays_dir"],
    "exercises": TQ_CONFIG["exercises"],
    "drop_contaminated": True,
    "contaminated_reps": TQ_CONFIG["contaminated_reps"],
    "train_on_suspect": False,
    "seeds": [42],                    # both baselines are deterministic
    "logreg_C": 1.0,                  # sklearn default; not tuned
    "logreg_max_iter": 2000,
    "dtw_normalise_by_length": True,  # accumulated cost / (n + m)
    "dtw_band": None,                 # no Sakoe-Chiba band
}


# --------------------------------------------------------------------------- #
# Threshold baseline features
# --------------------------------------------------------------------------- #

def rep_features(X: np.ndarray, duration_s: np.ndarray) -> np.ndarray:
    """[log duration, log mean acc range, log mean gyr range] per rep, from the segment."""
    acc = [i for i, n in enumerate(CHANNEL_NAMES) if "acc" in n]
    gyr = [i for i, n in enumerate(CHANNEL_NAMES) if "gyr" in n]
    ptp = np.ptp(X, axis=1)                                  # (n, 18) range per channel
    return np.stack([np.log(duration_s + 1e-6), np.log(ptp[:, acc].mean(1) + 1e-6), np.log(ptp[:, gyr].mean(1) + 1e-6)], axis=1).astype(np.float64)


def threshold_predict(F: np.ndarray, ex: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray, cfg: Dict[str, Any], with_exercise: bool, feature_cols: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """Fit a class-balanced multinomial logistic regression on tr, predict te."""
    n_ex = len(cfg["exercises"])
    def design(idx: np.ndarray) -> np.ndarray:
        f = F[idx][:, list(feature_cols)]
        if with_exercise:
            onehot = np.eye(n_ex)[ex[idx]]
            return np.hstack([f, onehot])
        return f
    scaler = StandardScaler().fit(design(tr))                # TRAIN only
    clf = LogisticRegression(C=cfg["logreg_C"], max_iter=cfg["logreg_max_iter"], class_weight="balanced")
    clf.fit(scaler.transform(design(tr)), y[tr])
    proba = clf.predict_proba(scaler.transform(design(te)))
    return proba.argmax(1), proba.max(1)


# --------------------------------------------------------------------------- #
# DTW baseline
# --------------------------------------------------------------------------- #

def dtw_distance(a: np.ndarray, b: np.ndarray, normalise: bool = True) -> float:
    """Multivariate DTW with Euclidean local cost, vectorised over anti-diagonals.

    a: (n, C), b: (m, C).  No band.  Returns accumulated cost, divided by
    n + m when ``normalise``.
    """
    n, m = len(a), len(b)
    cost = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))      # (n, m)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for k in range(2, n + m + 1):                                       # cells with i + j = k (1-based)
        i = np.arange(max(1, k - m), min(n, k - 1) + 1)
        j = k - i
        best = np.minimum(np.minimum(D[i - 1, j], D[i, j - 1]), D[i - 1, j - 1])
        D[i, j] = cost[i - 1, j - 1] + best
    d = float(D[n, m])
    return d / (n + m) if normalise else d


def raw_rep_slices(meta: pd.DataFrame, rc: RepCounter, session_file: str, subject_col: str = "subject") -> List[np.ndarray]:
    """Raw-length low-passed (T_rep, 18) slices for every row of a meta table."""
    cache: Dict[Tuple[str, str], np.ndarray] = {}
    out = []
    for _, r in meta.iterrows():
        key = (r[subject_col], r["exercise"])
        if key not in cache:
            cache[key] = rc.lowpass(load_recording(key[0], key[1], session_file))
        out.append(cache[key][int(r["start"]) : int(r["end"]) + 1])
    return out


def dtw_predict(test_slices: List[np.ndarray], test_ex: np.ndarray, test_subject: str, templates: pd.DataFrame, template_slices: List[np.ndarray],
                scaler: StandardScaler, train_subjects: Sequence[str], cfg: Dict[str, Any], mode: str) -> Tuple[np.ndarray, np.ndarray, int]:
    """1-NN over typed templates.  mode = 'subject' (own templates) or 'loso' (training subjects' templates)."""
    preds, confs, n_fallback = [], [], 0
    for seg, e in zip(test_slices, test_ex):
        ename = cfg["exercises"][e]
        if mode == "subject":
            sel = templates[(templates.subject == test_subject) & (templates.exercise == ename)]
            if len(sel) == 0:
                n_fallback += 1
                sel = templates[(templates.subject.isin(train_subjects)) & (templates.exercise == ename)]
        else:
            sel = templates[(templates.subject.isin(train_subjects)) & (templates.exercise == ename)]
        if len(sel) == 0:
            raise RuntimeError(f"no templates for {ename}")
        a = scaler.transform(seg)
        dists = np.array([dtw_distance(a, scaler.transform(template_slices[i]), cfg["dtw_normalise_by_length"]) for i in sel.index])
        labels = sel["label"].to_numpy()
        k = int(dists.argmin())
        preds.append(int(labels[k]))
        # Confidence proxy: softmin over the per-class minimum distances.
        class_min = np.array([dists[labels == c].min() if (labels == c).any() else np.inf for c in range(3)])
        w = np.exp(-(class_min - class_min.min()))
        confs.append(float(w.max() / w.sum()))
    return np.asarray(preds), np.asarray(confs, np.float32), n_fallback


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #

def evaluate_baseline(name: str, note: str, predict_fold, data: Dict[str, np.ndarray], cfg: Dict[str, Any], res_dir: Path) -> Dict[str, Any]:
    """Run one baseline over LOSO folds (seed axis degenerate) and write its artefacts."""
    y, groups, ex, suspect, rows = data["y"], data["groups"], data["exercise_id"], data["suspect"], data["row"]
    fold_rows, frames = [], []
    for seed in cfg["seeds"]:
        for fold, (test_subject, tv_idx, te_idx) in enumerate(loso_folds(groups), start=1):
            tr_idx = tv_idx if cfg["train_on_suspect"] else tv_idx[~suspect[tv_idx]]
            train_subjects = sorted(np.unique(groups[tr_idx]).tolist())
            assert_disjoint_subjects(train_subjects, [test_subject])
            t0 = time.perf_counter()
            yp, cf, extra = predict_fold(tr_idx, te_idx, test_subject, train_subjects)
            elapsed = time.perf_counter() - t0
            yt = y[te_idx]
            m_all, m_ns = metrics(yt, yp), metrics(yt[~suspect[te_idx]], yp[~suspect[te_idx]])
            row = {"seed": seed, "fold": fold, "test_subject": test_subject, "train_subjects": ",".join(train_subjects), "n_train": int(len(tr_idx)), "eval_time_s": elapsed, **extra}
            row.update({f"all_{k}": v for k, v in m_all.items()})
            row.update({f"nonsuspect_{k}": v for k, v in m_ns.items()})
            fold_rows.append(row)
            frames.append(pd.DataFrame({"seed": seed, "fold": fold, "rep_row": rows[te_idx], "subject": groups[te_idx], "exercise": [cfg["exercises"][i] for i in ex[te_idx]], "y_true": yt, "y_pred": yp,
                                        "true_label": [QUALITY_LABELS[i] for i in yt], "pred_label": [QUALITY_LABELS[i] for i in yp], "confidence": cf, "suspect": suspect[te_idx], "correct": (yt == yp).astype(int), "duration_s": data["duration_s"][te_idx]}))
            LOG.info("%s fold %d (%s): acc=%.3f macroF1=%.3f per-class F1 %s%s", name, fold, test_subject, m_all["accuracy"], m_all["macro_f1"], [round(m_all[f"{l}_f1"], 3) for l in QUALITY_LABELS], f" {extra}" if extra else "")
    preds = pd.concat(frames, ignore_index=True)
    preds.to_csv(res_dir / f"predictions_{name}.csv", index=False)
    cm_frame(preds.y_true.to_numpy(), preds.y_pred.to_numpy()).to_csv(res_dir / f"confusion_{name}.csv")
    per_seed = {}
    for seed in cfg["seeds"]:
        ps = preds[preds.seed == seed]
        per_seed[seed] = {"all": metrics(ps.y_true.to_numpy(), ps.y_pred.to_numpy()), "nonsuspect": metrics(ps[~ps.suspect].y_true.to_numpy(), ps[~ps.suspect].y_pred.to_numpy()),
                          "per_exercise": {e: metrics(ps[ps.exercise == e].y_true.to_numpy(), ps[ps.exercise == e].y_pred.to_numpy()) for e in cfg["exercises"]},
                          "per_subject": {s: metrics(g.y_true.to_numpy(), g.y_pred.to_numpy()) for s, g in ps.groupby("subject")}}
    seeds = list(per_seed)
    df = pd.DataFrame(fold_rows)
    summary = {k: mean_std([per_seed[s]["all"][k] for s in seeds]) for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1", *[f"{l}_f1" for l in QUALITY_LABELS])}
    summary["nonsuspect_macro_f1"] = mean_std([per_seed[s]["nonsuspect"]["macro_f1"] for s in seeds])
    summary["per_fold_macro_f1"] = {f"fold{f}": mean_std(df[df.fold == f]["all_macro_f1"].tolist()) for f in sorted(df.fold.unique())}
    summary["fold_spread_macro_f1"] = {"min": float(df["all_macro_f1"].min()), "max": float(df["all_macro_f1"].max())}
    summary["per_exercise_macro_f1"] = {e: mean_std([per_seed[s]["per_exercise"][e]["macro_f1"] for s in seeds]) for e in cfg["exercises"]}
    summary["per_subject_macro_f1"] = {sub: mean_std([per_seed[s]["per_subject"][sub]["macro_f1"] for s in seeds]) for sub in sorted(per_seed[seeds[0]]["per_subject"])}
    summary["n_seeds"] = len(seeds)
    LOG.info("%s: macro-F1 ~%.1f%% (fold range %.1f..%.1f), accuracy ~%.1f%%, per-class F1 %s", name, 100 * summary["macro_f1"]["mean"], 100 * summary["fold_spread_macro_f1"]["min"], 100 * summary["fold_spread_macro_f1"]["max"], 100 * summary["accuracy"]["mean"], {l: round(100 * summary[f"{l}_f1"]["mean"], 1) for l in QUALITY_LABELS})
    return {"note": note, "summary": summary, "folds": fold_rows, "per_seed": per_seed, "confusion_pooled": cm_frame(preds.y_true.to_numpy(), preds.y_pred.to_numpy()).values.tolist()}


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--arrays_dir", type=Path, default=None)
    p.add_argument("--output_dir", type=Path, default=Path("outputs") / "quality" / "baselines")
    p.add_argument("--skip_dtw", action="store_true")
    args = p.parse_args(argv)
    cfg = copy.deepcopy(BASELINE_CONFIG)
    if args.arrays_dir is not None:
        cfg["arrays_dir"] = str(args.arrays_dir)
    res_dir = args.output_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(args.output_dir / "baselines.log", encoding="utf-8")], force=True)
    import torch
    env = environment_info(torch.device("cpu"))

    data = load_quality_arrays({**TQ_CONFIG, **cfg})
    X, y, ex, groups = data["X"], data["y"], data["exercise_id"], data["groups"]
    F = rep_features(X, data["duration_s"])
    results: Dict[str, Any] = {}

    # ---- 1. threshold baselines ------------------------------------------ #
    def make_threshold(with_exercise: bool, cols: Sequence[int]):
        def fold_fn(tr, te, test_subject, train_subjects):
            yp, cf = threshold_predict(F, ex, y, tr, te, cfg, with_exercise, cols)
            return yp, cf, {}
        return fold_fn
    results["threshold_2feat"] = evaluate_baseline("threshold_2feat", "logistic regression on [log duration, log acc range]; fit on training subjects only; deterministic", make_threshold(False, [0, 1]), data, cfg, res_dir)
    results["threshold_feat_exercise"] = evaluate_baseline("threshold_feat_exercise", "logistic regression on [log duration, log acc range, log gyr range] + exercise one-hot; fit on training subjects only; deterministic", make_threshold(True, [0, 1, 2]), data, cfg, res_dir)

    # ---- 2. DTW-to-template baselines ------------------------------------ #
    if not args.skip_dtw:
        rc = RepCounter(verbose=False)
        meta = pd.read_csv(Path(cfg["arrays_dir"]) / "rep_meta.csv").iloc[data["row"]].reset_index(drop=True)
        templates = pd.read_csv(Path(cfg["arrays_dir"]) / "template_meta.csv")
        LOG.info("loading raw-length rep slices for DTW (%d reps, %d templates)", len(meta), len(templates))
        rep_slices = raw_rep_slices(meta, rc, "test.txt")
        template_slices = raw_rep_slices(templates, rc, "template_session.txt")
        def make_dtw(mode: str):
            def fold_fn(tr, te, test_subject, train_subjects):
                scaler = StandardScaler().fit(np.concatenate([rep_slices[i] for i in tr], axis=0))   # TRAIN subjects only
                yp, cf, nfb = dtw_predict([rep_slices[i] for i in te], ex[te], test_subject, templates, template_slices, scaler, train_subjects, cfg, mode)
                return yp, cf, {"n_template_fallbacks": nfb}
            return fold_fn
        results["dtw_subject_templates"] = evaluate_baseline("dtw_subject_templates", "published protocol: 1-NN DTW to the held-out subject's OWN 3 typed templates (subject-calibrated, NOT subject-independent)", make_dtw("subject"), data, cfg, res_dir)
        results["dtw_loso_templates"] = evaluate_baseline("dtw_loso_templates", "subject-independent: 1-NN DTW to the 4 training subjects' typed templates (12 per exercise)", make_dtw("loso"), data, cfg, res_dir)

    rows = [{"baseline": n, "fold": r["fold"], "test_subject": r["test_subject"], "accuracy": r["all_accuracy"], "macro_f1": r["all_macro_f1"], "nonsuspect_macro_f1": r["nonsuspect_macro_f1"], **{f"{l}_f1": r[f"all_{l}_f1"] for l in QUALITY_LABELS}} for n, res in results.items() for r in res["folds"]]
    pd.DataFrame(rows).to_csv(res_dir / "results.csv", index=False)
    out = {"protocol": "subject-level LOSO over s1..s5, fit on the 4 training subjects' non-suspect reps, evaluated on the held-out subject (all reps and non-suspect reps); same contamination drops as train_quality.py",
           "n_reps_after_exclusion": int(len(y)), "dropped_contaminated_reps": data["dropped"], "config": cfg, "environment": env, "baselines": results, "label_names": QUALITY_LABELS}
    with (res_dir / "results.json").open("w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, default=str)
    LOG.info("==================== BASELINES ====================")
    for n, res in results.items():
        s = res["summary"]
        LOG.info("%-26s macro-F1 ~%.1f%%  acc ~%.1f%%  per-class F1 %s  per-exercise %s", n, 100 * s["macro_f1"]["mean"], 100 * s["accuracy"]["mean"], {l: round(100 * s[f"{l}_f1"]["mean"], 1) for l in QUALITY_LABELS}, {e: round(100 * v["mean"], 1) for e, v in s["per_exercise_macro_f1"].items()})
    LOG.info("written %s", res_dir.resolve())


if __name__ == "__main__":
    main()
