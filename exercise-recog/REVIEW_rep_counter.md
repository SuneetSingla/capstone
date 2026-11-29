# Rep counter review (madhav/src/preprocessing) with measurements

Scope: `filters.py`, `channel_selector.py`, `rep_counter.py`, `loader.py`,
`configs/config.yaml` and `segment_recordings` in `train_loso.py` of the
`madhav` repository, read on 2026-09-07. Nothing in that repository was
modified. The numbers in this review were measured by running that
RepCounter unchanged on correctly loaded data (a throwaway harness; the
per-recording table is preserved in `outputs/rep_counter_eval_madhav.csv`).

**Status:** the replacement lives in this workspace as `rep_counter.py`
with `rep_counter_eval.py` as its evaluation, and has no dependency on the
madhav folder. It addresses every item below; the README section
"Repetition counter" has the held-out numbers. The rest of this file is the
review of the original code and remains valid as the record of what was
wrong and why.

## Ground truth exists already (reviewer item 4)

Description.pdf defines the recording protocol, so no manual counting is
needed for total counts:

| File | Content | Reps per recording |
|---|---|---|
| test.txt | 10 repetitions x 3 execution types | 30 |
| template_session.txt | 3 executions x 3 execution types | 9 |

That gives 25 test recordings and 25 template recordings per unit pair with
a known count, across all five subjects and all five exercises in scope.
The measurements below confirm it independently: with correctly loaded data
the counter returns 28 on 20 of 25 test sessions, which is 30 minus the two
edge reps it drops by construction (item 8).

What the protocol does not give is rep boundaries or per-execution-type
segments inside test.txt. `template_times.txt` gives one start/end interval
per execution type inside template_session.txt only. If boundary accuracy
is needed, that has to be annotated by hand; count MAE and within-one-rep
accuracy do not.

## Finding 0 (not on the reviewer's list, and the most serious): the loader glues two different sessions together as "two sensors"

`loader.py` reads `test.txt` as sensor 0 and `template_session.txt` as
sensor 1 from the same unit folder, truncates both to the shorter length,
and concatenates them to 18 channels. Those are two different recording
sessions of one sensor unit, not two synchronised units. Consequences,
measured:

| Effect | Value |
|---|---|
| Recording length after truncation | 945 to 2187 samples |
| Length of the actual test session | 5093 to 6068 samples |
| Rep count returned | mean 6.9, range 1 to 15 |
| Channel picked as reference | 6 different channels across recordings |

Roughly 60 to 80 percent of every test session is discarded, the second
half of the feature vector belongs to a different time, and the "trials"
loop `u1..u5` loads the same session five times from five sensor
placements, so the 125 "recordings" are 25 sessions repeated. Any accuracy
reported by `train_loso.py` on top of this is not interpretable. This has
to be fixed before anything else: load `u1/test.txt` and `u2/test.txt`
side by side, exactly as `train_recognition.py` does in `build_arrays_from_raw`.

## Item 5: filters.py and channel_selector.py

`butterworth_lowpass` uses `scipy.signal.filtfilt`, so it is zero-phase.
Peaks and valleys are not shifted. Two caveats for the report: filtfilt is
non-causal and therefore only valid offline, not on the ESP32 stream, and
the effective cutoff depends on the `fs` passed in (see item 6).

`select_best_channel` never sees labels, so there is no label leakage. It
is selected per recording. On correctly loaded data it is nevertheless
consistent: `u2_acc_x` is chosen in 24 of 25 test sessions and 24 of 25
template sessions. On the glued data it is not consistent (six different
channels), which again points at the loader.

The docstring claim that the score is "normalised to be scale-invariant" is
wrong. The score is variance divided by peak-to-peak range, which scales
linearly with signal amplitude (checked numerically: scaling a signal by 10
scales the score by 10). Accelerometer channels have a range of order 1 to
10 m/s^2, gyroscope about 0.1 to 1 rad/s, magnetometer about 0.01 to 0.05,
so the selector is effectively "pick the largest accelerometer channel".
That may be fine, but it should be stated as such, or replaced with a
unit-free criterion such as spectral peakiness in the 0.1 to 1 Hz band
computed on standardised channels.

## Item 6: fs never reaches the RepCounter correctly

`config.yaml` sets `preprocessing.sampling_rate: 100` and
`train_loso.py`, `train.py` and `evaluate.py` all pass it straight into
`RepCounter(fs=...)`. PTED is 25 Hz. Effects with the config as it stands:

* The filter's normalised cutoff is 5/50 = 0.1 of Nyquist. At the real 25 Hz
  that is an effective cutoff of 1.25 Hz, not 5 Hz.
* `min_peak_distance = 40` samples is 1.6 s at 25 Hz, not 0.4 s.

Measured on correctly loaded test sessions (truth 30):

| Setting | MAE | within +/- 1 | exact | notes |
|---|---|---|---|---|
| config as-is (fs=100, 5 Hz, 40 samples) | 2.04 | 12 % | 0 % | 20 of 25 sessions return exactly 28 |
| fs=25, cutoff 5 Hz, 40 samples (1.6 s) | 2.00 | 36 % | 16 % | over-counts s5 (up to 40) |
| fs=25, cutoff 5 Hz, 10 samples (0.4 s) | 4.56 | 8 % | 0 % | heavy over-counting (up to 52) |

Template sessions (truth 9) behave the same way: MAE 2.08, 1.52 and 2.16.

So the wrong fs has been silently doing useful work: it makes the filter
much stronger and the minimum peak spacing much longer, both of which suit
reps that take several seconds. Simply changing `sampling_rate` to 25 makes
the counts worse. The right fix is to set `sampling_rate: 25` and then
choose the cutoff and minimum distance deliberately in physical units
(a cutoff around 1 to 1.5 Hz and a minimum spacing around 1.5 to 2 s
reproduce today's behaviour explicitly), and to print the resolved
`fs`, cutoff and spacing in seconds at start-up.

## Item 7: parameter tuning and leakage

The three constants are global and were, as far as the code shows, not
derived from any subject split. The table above is itself a warning: I
evaluated on all 25 sessions, which is fine for diagnosing bugs but must
not be used to pick the final values. Pick them on the four training
subjects of each LOSO fold, or fix them from priors (rep duration of a
physiotherapy movement is seconds, so a cutoff around 1 Hz and a minimum
spacing above 1 s are defensible without looking at test data) and keep
them constant across folds.

## Item 8: edge reps are dropped

`_boundaries_from_valleys` returns valley-to-valley intervals, so the
movement before the first valley and after the last valley is never a
segment. With N valleys this yields N-1 reps. The data shows it directly:
the counter returns 28 for a 30-rep session on 20 of 25 recordings. Options,
in order of preference: add a boundary at the signal start and end when the
distance to the first/last valley is at least half the median rep length;
or count peaks instead of valley intervals for the count while keeping
valley intervals for segmentation; or at least document the bias of up to
two reps per recording.

## Item 9: zero padding then standardisation

`_extract_segment` zero-pads short segments symmetrically to `pad_length`
and centre-crops long ones. The padded region is a flat zero block that,
after per-channel standardisation, becomes a large constant offset the
model can key on (it encodes rep duration). Resampling every rep to a fixed
length (`scipy.signal.resample` or linear interpolation) removes both the
artefact and the duration confound. If padding must stay, pad with the
edge value and pass a mask to the model.

Also note `pad_length: 200` was chosen for 100 Hz. At 25 Hz a rep of 7 s is
175 samples, so long reps are centre-cropped and lose their start and end.

## Item 10: silent skips

`segment_recordings` wraps `process` in a bare `except Exception` and only
prints. In this evaluation there were zero exceptions in every setting, so
nothing is currently being dropped, but that is luck, not design. Count
the skips, log which files, and fail the run if the count is non-zero or
if any subject loses more than a set fraction of its recordings.

## Suggested order of work

1. Fix `loader.py` to read u1 and u2 `test.txt` side by side, and drop the
   `u1..u5` trials loop. Re-run everything after this; earlier numbers are void.
2. Set `sampling_rate: 25`, express cutoff and min spacing in seconds, print
   them at start-up (item 6).
3. Fix the edge-rep bias (item 8) and switch to resampling (item 9).
4. Choose parameters on training subjects only (item 7).
5. Report count MAE and within-one-rep accuracy against the protocol truth
   (30 for test, 9 for template) per subject and exercise (item 4), using
   the harness in this folder as the starting point.

## Addendum: how the replacement in this workspace addresses each item

| Item | In `rep_counter.py` |
|---|---|
| Loader glues sessions | `load_recording` reads u1 and u2 `test.txt` side by side, same as the recognition builder |
| 4 ground truth | `PROTOCOL_REPS` = 30 for test, 9 for template; `rep_counter_eval.py` reports MAE, within-one-rep and exact accuracy |
| 5 filter | `filtfilt`, zero-phase; documented as offline-only |
| 5 channel selection | z-scored channels, periodicity of the autocorrelation; label-free; picks `u2_acc_x` in 25 of 50 recordings; old criterion kept as ablation |
| 6 sampling rate | `fs_hz` asserted equal to 25; spacing in seconds; resolved samples logged at construction |
| 7 tuning leakage | grid chosen per LOSO fold on training subjects; all folds chose the same values, shipped as defaults; held-out number quoted |
| 8 edge reps | one rep per peak bounded by valleys or the recording edges; `edge_policy="drop"` ablation shows the under-count |
| 9 padding | linear resampling to a fixed length; duration returned separately |
| 10 silent skips | exceptions counted per recording and reported; zero in the evaluation |
