# SmartRehab exercise recognition (Deep TCN + MLP, PTED dataset)

Training and evaluation pipeline for the exercise-recognition component of
SmartRehab (BNO055 IMU + ESP32). Everything lives in one script,
`train_recognition.py`, with three sub-commands: `build`, `train`, `predict`.

The reference code it replaces is kept untouched in
`../deeptcn_mlpclassifier/old/` (`train_deeptcn_mlp.py`, `import.py`).

## Scope (preliminary, fixed on purpose)

| Item | Value |
|---|---|
| Dataset | PTED, Yurtman & Barshan, subjects s1..s5 |
| Sampling rate | 25 Hz (asserted; any other value aborts) |
| Exercises | e1, e3, e4, e6, e8 -> labels 0..4 |
| Sensor units | u1, u2 (9 channels each: acc, gyr, mag x/y/z) -> 18 channels |
| Window | 128 samples = 5.12 s, stride 64 (50 % overlap) |
| Windows | 2120 x 128 x 18 |
| Evaluation | Leave-One-Subject-Out (LOSO), 5 folds |

Recordings are the `test.txt` sessions, which contain 10 repetitions of each
of three execution types (correct, fast, low-amplitude). The model therefore
recognises the exercise regardless of how well it was performed.

## Setup

```
pip install -r requirements.txt
```

Tested with Python 3.11, torch 2.11 (CUDA), numpy 2.4, scikit-learn 1.8,
pandas 3.0, scipy 1.17 (used by `rep_counter.py` and the optional low-pass filter).

## (a) Build arrays from the raw dataset

```
python train_recognition.py build --data_path ../deeptcn_mlpclassifier/physical+therapy+exercises+dataset --output_dir arrays
```

Writes `arrays/X.npy` (2120, 128, 18) float32, `arrays/y.npy` int64,
`arrays/groups.npy` subject ids, and `arrays/arrays_meta.json` with the class
and subject counts plus the config used. If `--data_path` is omitted the
script looks for the dataset next to itself and then in
`../deeptcn_mlpclassifier/`.

## (b) Run LOSO training + evaluation

From prebuilt arrays (default paths shown):

```
python train_recognition.py train --x_path arrays/X.npy --y_path arrays/y.npy --groups_path arrays/groups.npy --run_name deeptcn_mlp_group
```

Straight from the raw dataset (build + train in one go):

```
python train_recognition.py train --data_path ../deeptcn_mlpclassifier/physical+therapy+exercises+dataset
```

Useful overrides: `--norm {batch,group,layer}`, `--no_augment`, `--seed`,
`--epochs`, `--patience`, `--batch_size`, `--lr`, `--device cpu`. Every
hyper-parameter has a single source of truth, the `CONFIG` dict at the top of
the script; flags only override it and the resolved config is written to
`results/config.json` and into every checkpoint.

### Protocol (what happens inside a fold)

1. One subject is the test set.
2. Of the four remaining subjects, one whole subject is held out for
   validation (chosen by a seeded RNG). A random window split is never used
   because neighbouring windows overlap by 50 % and would leak.
3. `StandardScaler` is fitted on the training windows only, applied to
   validation and test, and saved as `scalers/standard_scaler_fold_k.joblib`.
4. Augmentation (jitter, scaling, small circular shift, short time mask) runs
   only inside the training `DataLoader`.
5. Early stopping on validation loss; the best epoch is checkpointed.
6. The test subject is evaluated once with that checkpoint.
7. The script asserts that no subject appears in two splits.

Convolutions are causal (left padding only), so a prediction at time t never
sees samples after t.

### Outputs

```
outputs/<run_name>/
  train.log
  checkpoints/<run_name>_fold_k.pt   model_state_dict, fold, test_subject,
                                     validation_subject, config, scaler path,
                                     best epoch, label names
  scalers/standard_scaler_fold_k.joblib
  results/config.json
          results.csv                per-fold accuracy, macro P/R/F1, best
                                     epoch, train time, latency
          results.json               per-fold rows + mean/std (ddof=0) +
                                     config + environment
          confusion_matrix_fold_k.{npy,csv}
          confusion_matrix_sum_all_folds.csv
          predictions_fold_k.csv     window_index, subject, y_true, y_pred,
                                     exercise names, softmax confidence
          train_history_fold_k.csv   train/val loss and LR per epoch
```

`predictions_fold_k.csv` is what you use for error analysis (for example the
s1 e8 confusion). `window_index` indexes into `arrays/X.npy`.

### Latency

`offline_batched_latency_ms_per_window` is batched inference on the training
machine (GPU or CPU, named in `results.json` under `environment.device_name`),
including host-to-device transfer. It is **not** ESP32 latency. Measuring
real edge latency on the target hardware is future work.

### BatchNorm vs GroupNorm under small-subject LOSO

With only three training subjects per fold (a fourth is held out for
validation), BatchNorm's running statistics are estimated from very few
subjects and are frozen at test time, so a held-out
subject with different feature statistics is normalised with the wrong
numbers. GroupNorm and LayerNorm normalise each window on its own, carry no
cross-subject statistics, and are independent of batch size, which also suits
single-window inference on the device. BatchNorm trains faster and can be
folded into the convolution weights. Both were run with the full protocol;
see the results section below. The default in `CONFIG["norm"]` is the setting
that scored higher; override with `--norm` to reproduce the comparison.

## (c) Single-window inference (deployment entry point)

```python
import numpy as np
from train_recognition import predict, Predictor

window = np.load("some_window.npy")          # shape (128, 18), raw sensor units,
                                             # channels: u1 acc/gyr/mag, u2 acc/gyr/mag
label, confidence = predict(
    window,
    "outputs/deeptcn_mlp_group/checkpoints/deeptcn_mlp_group_fold_1.pt",
    "outputs/deeptcn_mlp_group/scalers/standard_scaler_fold_1.joblib",  # optional
)
print(label, confidence)                     # e.g. ('e8', 0.97)

# For many windows load the model once:
clf = Predictor("outputs/deeptcn_mlp_group/checkpoints/deeptcn_mlp_group_fold_1.pt")
label, confidence = clf.predict(window)
probs = clf.predict_proba(window)            # all 5 class probabilities
```

Command line:

```
python train_recognition.py predict --window some_window.npy --checkpoint outputs/deeptcn_mlp_group/checkpoints/deeptcn_mlp_group_fold_1.pt
```

`label` is the exercise name (`e1|e3|e4|e6|e8`); the integer label is its
position in the checkpoint's `label_names`. If `--scaler` is omitted the
scaler saved next to the checkpoint is used. The window is standardised with
the same per-fold scaler the model was trained with; feeding raw (unscaled)
data is correct, the function scales internally.

Note that each fold checkpoint was trained on only three subjects (a fourth
was the validation subject, the fifth the test subject). For deployment
choose one fold (or retrain on all five subjects with the same script once the
protocol is frozen) and keep the checkpoint and its scaler together.

## How to read the recognition numbers (caveats, stated up front)

* **The task is easy by construction.** The five exercises (e1, e3, e4, e6,
  e8) are kinematically distinct movements recorded with two body-worn IMUs.
  Four of five subjects are classified perfectly by almost every run. High
  accuracy therefore mostly reflects how separable the classes are, not the
  strength of this particular model. A linear or nearest-centroid baseline
  should be reported alongside it.
* **The real difficulty is subject-independent generalisation.** All errors
  come from one or two subjects, and the failure mode is a confident
  collapse of one class onto another (s1's e8 windows predicted as e3 or e6
  with softmax confidence above 0.99), not borderline confusion. With five
  subjects, one hard subject moves the mean by 4 points.
* **Seed variance is large.** The same architecture and protocol gives mean
  LOSO accuracies between roughly 0.96 and 1.00 depending only on the seed
  and the randomly chosen validation subject. Any single-seed number,
  including every number in the older results folders, is not trustworthy on
  its own. Quote the multi-seed mean with its std and the seed count, rounded
  to one decimal in percent. Four significant figures on a five-subject,
  few-seed experiment is false precision.
* **GroupNorm vs BatchNorm is within seed noise.** GroupNorm is the default
  because it scored higher on average and has the smaller fold spread, but
  the gap is smaller than the seed-to-seed spread. Do not present it as a
  finding; present it as a documented engineering choice with a sensible
  justification (batch-size independence for single-window inference).
* **Windows are not independent samples.** Windows overlap by 50 %, so
  per-window accuracy overstates the effective test-set size. Report the
  number of subjects and recordings, not just the number of windows.

## Results

All numbers below were produced by `train_recognition.py` on 2026-09-06/07 with the config in `outputs/<run>/results/config.json` (augmentation on, 50 epochs max, patience 10, batch 32, AdamW 1e-3) on an NVIDIA GeForce RTX 3050 6GB laptop GPU, torch 2.11. Model size is 81,733 trainable parameters. Nothing here is hand-edited: `compare_runs.py outputs/deeptcn_mlp_*` regenerates the tables from `results.json` files.

### Headline (5 seeds x 5 LOSO folds, std over seeds)

| norm | accuracy | macro F1 | per-seed accuracy range |
|---|---|---|---|
| batch | ~98.1% +/- 1.8 | ~97.5% +/- 2.5 | 96.0 to 100.0 |
| group (default) | ~98.9% +/- 1.7 | ~98.8% +/- 1.8 | 95.6 to 100.0 |

Quote it as "about 99% +/- 2 over 5 seeds and 5 LOSO folds" for GroupNorm. The GroupNorm minus BatchNorm gap is under one point against a seed spread of about two points, so it is inside the noise.

### Per run (mean over the 5 folds; fold std with ddof=0)

| run | norm | seed | accuracy | macro P | macro R | macro F1 | per-fold acc (s1..s5) |
|---|---|---|---|---|---|---|---|
| deeptcn_mlp_batch | batch | 42 | 0.960 +/- 0.080 | 0.940 | 0.960 | 0.947 +/- 0.106 | 0.800 1.000 1.000 1.000 1.000 |
| deeptcn_mlp_batch_seed43 | batch | 43 | 0.984 +/- 0.033 | 0.988 | 0.984 | 0.983 +/- 0.034 | 0.919 1.000 1.000 1.000 1.000 |
| deeptcn_mlp_batch_seed44 | batch | 44 | 1.000 +/- 0.001 | 1.000 | 0.999 | 1.000 +/- 0.001 | 1.000 0.998 1.000 1.000 1.000 |
| deeptcn_mlp_batch_seed45 | batch | 45 | 0.960 +/- 0.080 | 0.933 | 0.960 | 0.944 +/- 0.112 | 0.800 1.000 1.000 1.000 1.000 |
| deeptcn_mlp_batch_seed46 | batch | 46 | 1.000 +/- 0.000 | 1.000 | 1.000 | 1.000 +/- 0.000 | 1.000 1.000 1.000 1.000 1.000 |
| deeptcn_mlp_group | group | 42 | 0.956 +/- 0.049 | 0.969 | 0.955 | 0.952 +/- 0.054 | 0.873 0.931 0.975 1.000 1.000 |
| deeptcn_mlp_group_seed43 | group | 43 | 1.000 +/- 0.000 | 1.000 | 1.000 | 1.000 +/- 0.000 | 1.000 1.000 1.000 1.000 1.000 |
| deeptcn_mlp_group_seed44 | group | 44 | 1.000 +/- 0.000 | 1.000 | 1.000 | 1.000 +/- 0.000 | 1.000 1.000 1.000 1.000 1.000 |
| deeptcn_mlp_group_seed45 | group | 45 | 0.991 +/- 0.018 | 0.993 | 0.991 | 0.991 +/- 0.018 | 0.956 1.000 1.000 1.000 1.000 |
| deeptcn_mlp_group_seed46 | group | 46 | 0.998 +/- 0.003 | 0.998 | 0.998 | 0.998 +/- 0.003 | 1.000 0.998 1.000 0.993 1.000 |

Things worth stating in the report:

* **Seed variance is large.** The same architecture scores between 0.956 and
  1.000 mean LOSO accuracy depending on the seed and the randomly chosen
  validation subject. Never quote one seed.
* **Subject s1 is the hard fold.** Every BatchNorm error in seeds 42 and 43
  is on s1's e8 windows, predicted as e3 (all 91 windows, softmax confidence
  above 0.99) or as e6. See `outputs/deeptcn_mlp_batch/results/predictions_fold_1.csv`.
  GroupNorm seed 42 spreads its errors over s1, s2 and s3; the other four
  GroupNorm seeds are perfect or nearly so.
* **The validation signal is weak.** The held-out validation subject is often
  classified perfectly within a few epochs, so early stopping frequently
  triggers at epochs 1 to 6 and the validation loss barely discriminates
  between checkpoints.
* Offline batched latency is about 0.1 ms per window on the RTX 3050. This
  says nothing about ESP32 latency.

## Repetition counter (`rep_counter.py`)

Standalone module in this folder; it only imports the data loader and the
25 Hz constant from `train_recognition.py`. Pipeline: z-score every channel,
zero-phase Butterworth low-pass (offline only), pick one reference channel by
periodicity of its autocorrelation (unit-free, label-free), peaks and valleys
with `scipy.find_peaks` using spacing in seconds and prominence as a fraction
of range, one rep per peak bounded by neighbouring valleys or the recording
edges (inner boundaries at the signal minimum between adjacent peaks), and linear resampling of every rep to a fixed length (no zero padding).
The resolved parameters, including the derived sample counts, are logged at
construction so the sampling rate in use is always visible.

```
python rep_counter.py --subject s1 --exercise e1 --plot seg.png   # one recording
python rep_counter.py --all                                       # all 25 test sessions
python rep_counter_eval.py                                        # full evaluation
```

### Ground truth and evaluation

Description.pdf fixes the protocol: `test.txt` holds 10 reps x 3 execution
types = 30 reps and `template_session.txt` holds 3 x 3 = 9 reps, for every
subject and exercise. That gives 50 recordings with a known count and no
manual annotation. `rep_counter_eval.py` reports count MAE, within-one-rep
accuracy and exact-count accuracy against it.

Numeric parameters (cutoff, minimum spacing, prominence, detrending) were
chosen per LOSO fold on the four training subjects only, then applied once
to the held-out subject. All five folds chose the same values, which are now
the shipped defaults. The pooled held-out result is the number to quote:

| metric | pooled held-out, 50 recordings |
|---|---|
| count MAE | 0.34 |
| within +/- 1 rep | 96% |
| exact count | 72% |
| mean signed error | -0.06 |
| exceptions / skipped recordings | 0 |

Per fold (chosen parameters were identical in every fold):

| held-out subject | train MAE | held-out MAE | held-out within +/- 1 |
|---|---|---|---|
| s1 | 0.25 | 0.70 | 90% |
| s2 | 0.35 | 0.30 | 100% |
| s3 | 0.42 | 0.00 | 100% |
| s4 | 0.35 | 0.30 | 100% |
| s5 | 0.33 | 0.40 | 90% |

Ablations on all 50 recordings with the shipped defaults otherwise unchanged (in-sample, for diagnosis only):

| variant | MAE | within +/- 1 | exact | signed error |
|---|---|---|---|---|
| valley-to-valley only, edge reps dropped | 1.54 | 48% | 2% | -1.50 |
| channel picked by low-frequency energy | 4.58 | 70% | 28% | -4.50 |

Honest caveats:

* The choice of the periodicity criterion over the low-frequency-energy
  criterion was made after looking at counts on all 50 recordings. It is a
  two-way design decision, not a parameter fit, but it is not blind.
* The remaining errors are concentrated in a few recordings (for example
  s1/e6 and s5/e6 on test.txt). With 5 subjects, one bad recording moves
  the within-one-rep figure by 2 points.
* The filter is zero-phase and therefore non-causal. An on-device streaming
  counter needs a causal filter and re-evaluation.
* Counts are evaluated. Rep boundaries are not, because the protocol gives
  no boundary annotations for test sessions; that needs manual labelling.
