# SW-5 Evaluation report

Every metric named in `research/methodology.md` §5, in one place. All numbers are read from the saved experiment results
(`data/experiments/phase3`, `phase4`, `phase5`) by `ml/evaluation/report_evaluation.py`; nothing was retrained. Deployed package: `sw5-lightgbm-20261205T130103Z`.

High-risk class: final log10 Pc ≥ −6. Models: LRP (ESA's latest-risk baseline), logistic regression, random forest, LightGBM (Phase 3);
GRU, LSTM, TCN (Phase 4); calibrated LightGBM with conformal intervals and the decision policy (Phase 5).

## 1. Two targets

|  | Definition | Notes |
|---|---|---|
| **Task 1 · Regression** | Final log10 Pc of the last CDM | ESA's −30 value means "Pc ≈ 0" (41% of CDMs, ≈ 80% of eligible final targets). Evaluated on the clipped scale max(y, -10); the deployed model predicts the `delta` target |
| **Task 2 · Classification** | High risk if final Pc ≥ 10⁻⁶ | Threshold from the ESA Kelvins challenge (Uriot et al. 2021); configurable |

## 2. Splits

| Split | How | Events evaluated |
|---|---|---|
| S1 | Official ESA train/test split, reproduced: train 8,293 (66 high-risk) → test 2,167 (150 high-risk) | 2,167 (150 high-risk) |
| S2 | Repeated stratified **group** K-fold, grouped by probable same-chaser event clusters (5 folds; 5 repeats used) | 10,460 per repeat (216 high-risk) |
| S3 | Leave-mission-out: GroupKFold on mission id, 5 folds over 19 missions | 10,460 (216 high-risk) |
| S4 | Chronological expanding window on events with validated *inferred* dates (test years 2016-2018) | 6,208 (116 high-risk) |

The ESA files are anonymised: they hold no CDM creation date or TCA epoch, only time-to-TCA. A true chronological split is
therefore impossible; S4 uses dates inferred from the data and is reported as a secondary check only. S2 is the primary comparison.

## 3. Classification

**S1 · official ESA test (2,167 events, 150 high-risk)**

| Model | Precision | Recall | F1 | F2 | PR-AUC | ROC-AUC | Brier | Accuracy | TP | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LRP (latest risk, ESA baseline) | 0.646 | 0.767 | 0.701 | **0.739** | 0.665 | 0.944 | — | 95.5% | 115 | 63 | 35 |
| LRP, calibrated | 0.641 | 0.787 | 0.707 | **0.753** | 0.637 | 0.942 | 0.0520 | 95.5% | 118 | 66 | 32 |
| Logistic regression | 0.551 | 0.760 | 0.639 | **0.706** | 0.586 | 0.938 | 0.0538 | 94.0% | 114 | 93 | 36 |
| Random forest | 0.644 | 0.700 | 0.671 | **0.688** | 0.639 | 0.945 | 0.0497 | 95.2% | 105 | 58 | 45 |
| LightGBM | 0.604 | 0.600 | 0.602 | **0.601** | 0.577 | 0.941 | 0.0525 | 94.5% | 90 | 59 | 60 |
| GRU | 0.339 | 0.400 | 0.367 | **0.386** | 0.322 | 0.898 | 0.0644 | 90.4% | 60 | 117 | 90 |
| LSTM | 0.268 | 0.100 | 0.146 | **0.114** | 0.202 | 0.807 | 0.0667 | 91.9% | 15 | 41 | 135 |
| TCN | 0.588 | 0.133 | 0.217 | **0.158** | 0.332 | 0.860 | 0.0644 | 93.4% | 20 | 14 | 130 |

**S2 · grouped CV (10,460 events, 216 high-risk)** (Phase 4 networks: repeat r0 only)

| Model | Precision | Recall | F1 | F2 | PR-AUC | ROC-AUC | Brier | Accuracy | TP | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LRP (latest risk, ESA baseline) | 0.333 | 0.750 | 0.462 | **0.600** | 0.371 | 0.949 | — | 96.4% | 162 | 324 | 54 |
| LRP, calibrated | 0.334 | 0.776 | 0.467 | **0.613** | 0.350 | 0.942 | 0.0149 | 96.3% | 167 | 334 | 48 |
| Logistic regression | 0.285 | 0.746 | 0.413 | **0.564** | 0.363 | 0.949 | 0.0153 | 95.6% | 161 | 404 | 54 |
| Random forest | 0.351 | 0.753 | 0.479 | **0.613** | 0.428 | 0.955 | 0.0143 | 96.6% | 162 | 300 | 53 |
| LightGBM | 0.301 | 0.783 | 0.435 | **0.593** | 0.432 | 0.960 | 0.0145 | 95.8% | 169 | 394 | 46 |
| GRU | 0.178 | 0.500 | 0.262 | **0.367** | 0.216 | 0.885 | 0.0179 | 94.2% | 108 | 500 | 108 |
| LSTM | 0.188 | 0.370 | 0.249 | **0.310** | 0.183 | 0.832 | 0.0184 | 95.4% | 80 | 346 | 136 |
| TCN | 0.198 | 0.523 | 0.287 | **0.393** | 0.238 | 0.884 | 0.0176 | 94.6% | 113 | 459 | 103 |

F2 weights recall 4× more than precision: a missed high-risk event costs more than a false alarm. Brier is shown only for
probabilities (plain LRP is a score, not a probability). S2: Phase 3 rows are the mean over 5 repeats (TP/FP/FN rounded); the networks were run on repeat r0 only.

### Calibration (deployed LightGBM, isotonic)

| Split | Brier | ECE (expected calibration error) | F2 | PR-AUC |
|---|---|---|---|---|
| S1 | 0.0525 | 0.0513 | 0.601 | 0.577 |
| S2 | 0.0146 | 0.0037 | 0.586 | 0.428 |

Calibration curve, S1 test (equal-count bins; isotonic calibration produces few distinct values, so bins merge; a perfectly calibrated model has observed ≈ predicted):

| Bin | Mean predicted P(high risk) | Observed high-risk rate | Events |
|---|---|---|---|
| 1 | 0.0000 | 0.0028 | 1,086 |
| 2 | 0.0020 | 0.0086 | 583 |
| 3 | 0.0059 | 0.1012 | 257 |
| 4 | 0.1495 | 0.4813 | 241 |

## 4. Regression (log10 Pc, clipped at −10)

**S1 · official ESA test (2,167 events, 150 high-risk)**

| Model [target] | MAE | RMSE | MAE non-floor | MAE high-risk | MAE raw scale |
|---|---|---|---|---|---|
| LRP (latest risk, ESA baseline) | 0.431 | 1.209 | 0.796 | 1.747 | 5.21 |
| Random forest [clip] | 0.417 | 1.112 | 1.520 | 3.730 | 16.67 |
| Random forest [delta] | 0.414 | 1.092 | 1.490 | 3.620 | 16.66 |
| LightGBM [raw] | 0.446 | 1.436 | 1.958 | 13.004 | 3.34 |
| LightGBM [clip] | 0.397 | 1.091 | 1.465 | 3.565 | 16.64 |
| LightGBM [delta] | 0.398 | 1.087 | 1.465 | 3.540 | 16.64 |
| LightGBM [clip_l1] | 0.409 | 1.266 | 1.719 | 4.304 | 16.66 |
| LightGBM [delta_l1] | 0.384 | 1.136 | 1.497 | 3.773 | 16.63 |
| GRU [delta] | 0.461 | 1.091 | 1.421 | 3.254 | 16.67 |
| LSTM [delta] | 0.452 | 1.197 | 1.532 | 3.690 | 16.67 |
| TCN [delta] | 0.518 | 1.114 | 1.477 | 3.437 | 16.74 |

**S2 · grouped CV (10,460 events, 216 high-risk)**

| Model [target] | MAE | RMSE | MAE non-floor | MAE high-risk | MAE raw scale |
|---|---|---|---|---|---|
| LRP (latest risk, ESA baseline) | 0.373 | 1.143 | 0.685 | 1.582 | 5.18 |
| Random forest [clip] | 0.245 | 0.677 | 0.829 | 2.996 | 17.31 |
| Random forest [delta] | 0.243 | 0.685 | 0.812 | 2.834 | 17.30 |
| LightGBM [raw] | 0.201 | 0.865 | 1.068 | 10.704 | 2.84 |
| LightGBM [clip] | 0.232 | 0.682 | 0.802 | 2.816 | 17.29 |
| LightGBM [delta] | 0.232 | 0.686 | 0.795 | 2.781 | 17.29 |
| LightGBM [clip_l1] | 0.195 | 0.697 | 0.823 | 3.172 | 17.26 |
| LightGBM [delta_l1] | 0.200 | 0.690 | 0.759 | 2.786 | 17.26 |
| GRU [delta] | 0.289 | 0.775 | 0.803 | 2.565 | 17.26 |
| LSTM [delta] | 0.266 | 0.775 | 0.818 | 2.932 | 17.28 |
| TCN [delta] | 0.268 | 0.731 | 0.828 | 3.082 | 17.26 |

`raw`: final log10 Pc; `clip`: max(y, −10); `delta`: clipped final minus clipped latest input; `_l1`: trained with absolute error. The raw-scale MAE is dominated by the −30 floor and is shown only for completeness.

## 5. Operational (decision policy, Phase 5)

**S1 · official ESA test (2,167 events, 150 high-risk)**

| Policy | MANOEUVRE | REVIEW | REVIEW rate | NO-MANOEUVRE | Missed high-risk | False alarms* |
|---|---|---|---|---|---|---|
| interval only | 0 | 202 | 9.3% | 1,965 | **28** (18.7%) | 80 |
| interval + OOD | 0 | 226 | 10.4% | 1,941 | **26** (17.3%) | 102 |
| interval + classifier alarm | 0 | 227 | 10.5% | 1,940 | **25** (16.7%) | 102 |
| deployed: interval + OOD + alarm | 0 | 251 | 11.6% | 1,916 | **23** (15.3%) | 124 |
| LRP rule (two-way, no review) | 178 | 0 | 0.0% | 1,989 | **35** (23.3%) | 63 |
| calibrated classifier (two-way) | 149 | 0 | 0.0% | 2,018 | **60** (40.0%) | 59 |

**S2 · grouped CV (10,460 events, 216 high-risk)** (repeat r0)

| Policy | MANOEUVRE | REVIEW | REVIEW rate | NO-MANOEUVRE | Missed high-risk | False alarms* |
|---|---|---|---|---|---|---|
| interval only | 0 | 644 | 6.2% | 9,816 | **37** (17.1%) | 465 |
| interval + OOD | 0 | 769 | 7.4% | 9,691 | **34** (15.7%) | 587 |
| interval + classifier alarm | 0 | 728 | 7.0% | 9,732 | **35** (16.2%) | 547 |
| deployed: interval + OOD + alarm | 0 | 852 | 8.1% | 9,608 | **32** (14.8%) | 668 |
| LRP rule (two-way, no review) | 486 | 0 | 0.0% | 9,974 | **54** (25.0%) | 324 |
| calibrated classifier (two-way) | 519 | 0 | 0.0% | 9,941 | **54** (25.0%) | 357 |

\* Low-risk events flagged MANOEUVRE or REVIEW. The deployed policy (interval + OOD + alarm) misses the fewest high-risk events at the cost of an 8–12% review load.

## 6. ESA score (competition loss = MSE_HR ÷ F2)

| Split | Model [target] | MSE on high-risk events | F2 (pred ≥ −6) | Loss (lower is better) |
|---|---|---|---|---|
| S1 | LRP (latest risk, ESA baseline) | 0.513 | 0.739 | **0.694** |
| S1 | Random forest [clip] | 1.752 | 0.000 | **∞** (F2 = 0) |
| S1 | Random forest [delta] | 1.752 | 0.000 | **∞** (F2 = 0) |
| S1 | LightGBM [raw] | 1.752 | 0.000 | **∞** (F2 = 0) |
| S1 | LightGBM [clip] | 1.748 | 0.017 | **105.396** |
| S1 | LightGBM [delta] | 1.739 | 0.025 | **70.019** |
| S1 | LightGBM [clip_l1] | 1.752 | 0.000 | **∞** (F2 = 0) |
| S1 | LightGBM [delta_l1] | 1.733 | 0.033 | **52.412** |
| S1 | GRU [delta] | 1.630 | 0.057 | **28.452** |
| S1 | LSTM [delta] | 1.691 | 0.089 | **18.942** |
| S1 | TCN [delta] | 1.719 | 0.025 | **69.465** |
| S2 | LRP (latest risk, ESA baseline) | 0.457 | 0.600 | **0.762** |
| S2 | Random forest [clip] | 1.572 | 0.049 | **33.259** |
| S2 | Random forest [delta] | 1.555 | 0.065 | **24.496** |
| S2 | LightGBM [raw] | 1.561 | 0.049 | **33.027** |
| S2 | LightGBM [clip] | 1.416 | 0.140 | **10.214** |
| S2 | LightGBM [delta] | 1.441 | 0.141 | **10.404** |
| S2 | LightGBM [clip_l1] | 1.504 | 0.090 | **18.652** |
| S2 | LightGBM [delta_l1] | 1.382 | 0.163 | **8.661** |
| S2 | GRU [delta] | 1.259 | 0.223 | **5.641** |
| S2 | LSTM [delta] | 1.357 | 0.203 | **6.692** |
| S2 | TCN [delta] | 1.513 | 0.117 | **12.907** |

Predictions below −6 are clipped to −6.001 before scoring, as in the challenge. Our implementation reproduces the published LRP
score of 0.694 on the official test set (`tests/test_metrics.py`). Regression models trained on squared error rarely predict ≥ −6,
so their F2 and loss are poor: that is why the deployed system separates the regression estimate from the calibrated classifier.

## 7. Why never accuracy alone

On the S1 test set only 150 of 2,167 events (6.9%) are high risk. A model that always says "low risk" scores **93.1% accuracy** while missing every one of the 150 dangerous events (recall 0, F2 0). Accuracy is therefore shown in §3 only next to recall, F2 and PR-AUC; it is never used to choose a model.

