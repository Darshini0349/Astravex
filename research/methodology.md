# SW-5 Methodology

*Living document. Section status:*
* ***decided*** *= backed by verified data facts (see `dataset_report.md`);*
* ***implemented*** *= built and evaluated, with results in the named generated report;*
* ***proposed*** *= to be confirmed with experiments in the named phase.*

*Constants live in `configs/` (`data.yaml`, `baselines.yaml`, `sequence_models.yaml`, `uncertainty.yaml`).*

## 1. What is predicted (decided)

* **Unit of prediction:** one conjunction event (all CDMs sharing an `event_id`).
* **Inputs:** CDMs with `time_to_tca ≥ 2.0 d`, excluding the event's final CDM. Implemented in `ml/data_processing/events.py::input_mask`. The final CDM is never an input, even when it was issued before the cutoff.
* **Regression target (Task 1):** `risk` of the final CDM, in log10 Pc. This is ESA's self-computed Pc at the last update, **not** a physical-collision outcome.
* **Classification target (Task 2):** final log10 Pc ≥ −6, inclusive and configurable. Threshold from Uriot et al. (2021).
* **Eligible events:** ≥ 1 input CDM, and a final CDM with `time_to_tca < 1 d`. This is the competition's test-set rule. Events whose last CDM is ≥ 1 d before TCA have no trustworthy "final" estimate.
  * Ineligible events are kept in the data and counted in reports, but excluded from training targets and evaluation.
  * Counts (verified): 8,293 train (66 high-risk), 2,167 test (150 high-risk), 10,460 pooled (216 high-risk).

## 2. The −30 floor (decided facts; handling implemented in Phases 3 and 5)

* **Facts (verified):** stored risk never goes below −30.
  * 41% of all CDMs and ≈ 80% of eligible final targets are exactly −30.
  * −30 is a sentinel for "negligible", not a measured 10⁻³⁰.
* **Consequence:** plain MSE/MAE on log10 Pc is dominated by the floor mass and rewards predicting −30. That says nothing about the scientifically relevant high-risk region.
* **Options proposed in Phase 1**, and what became of them:
  1. *Hurdle model:* P(final at floor) × E[log10 Pc | not floor]. **Not built.** The deployed package answers the two
     questions separately: a calibrated classifier gives P(high risk), and conformal intervals give the magnitude on the
     clipped scale. Whether a hurdle model would do better was not tested.
  2. *Clipped target:* regress on max(y, c). **Implemented with c = −10**: below 10⁻¹⁰ the exact value is operationally
     irrelevant, and every regression metric is reported on this clipped scale.
     * Phase 3 compared three squared-error targets, raw, clipped, and `delta` (clipped final minus clipped latest input
       risk), with a selection rule fixed in advance (`baseline_report.md`).
     * The deployed package predicts quantiles of the `delta` target (Phase 5, §6).
  3. *Competition protocol:* MSE on high-risk events only, with low-risk predictions clipped to −6.001.
     **Implemented** for comparability with Uriot et al.; LRP reproduces the published loss of 0.694.
* **Always reported:** MAE on all eligible events, MAE on the non-floor subset, MSE_HR, and the competition loss MSE_HR / F₂.

## 3. Splits and leakage control

All four splits are **implemented** in Phase 2 (`ml/data_processing/splits.py`, stored in
`data/model_ready/esa/splits.parquet`; counts in `research/model_ready_report.md` §5).

| ID | Split | Purpose |
|---|---|---|
| S1 | **Official ESA split**: train-eligible (8,293; 66 high-risk) → test (2,167; 150 high-risk). Tuning only by CV inside train | Benchmark reproduction, comparable to the competition. Caveat: 10.9% of its test events share a probable chaser with training events |
| S2 | **Repeated stratified group K-fold** on all eligible events (10,460; 216 high-risk): 5 folds × 10 repeats; groups = probable same-chaser clusters; stratified on high / low / floor | **Primary model comparison.** 43–44 high-risk events per fold; paired bootstrap CIs vs LRP |
| S3 | **Leave-mission-out** (GroupKFold on `mission_id`, 5 folds over 19 missions) | Generalisation to an unseen ESA spacecraft |
| S4 | **Chronological expanding window** on events with validated inferred dates: test years 2016, 2017, 2018; train on all earlier dated events with a 3-day embargo | Temporal generalisation (train on the past, predict the future). Covers ~70% of eligible events; 2019 cannot be dated reliably |

**Why chaser groups (decided in Phase 2).**
* 12.4% of eligible events share a near-identical chaser orbit with another event of the same mission: the same debris object conjuncting repeatedly.
* A random split would put the same object on both sides, which is optimistic. Grouping is conservative.
* Constellation members in one shell may also be grouped, which only makes the CV harsher.
* S4 is the realistic setting: past encounters of the same pair are legitimately available there.

**Leakage rules** (enforced in code and tests; full table in `research/model_ready_report.md` §7):

1. **Event level.** No event appears in two partitions.
   * Cross-file identity uses `ml/data_processing/linkage.py`; verified zero train/test overlap.
   * In S2, probable same-chaser groups are never split; in S3, missions are never split.
2. **Temporal.** No feature may use any CDM with `time_to_tca < 2 d`, nor the final CDM.
   * A perturbation test proves feature invariance. It is verified to fail on an injected leak.
   * In S4, training events end ≥ 3 days before the test year.
3. **Preprocessing.** Scalers, imputers, encoders and calibration are fitted on the training fold only (Phase 3).
4. **S1 test set.** Never used for model or hyperparameter selection.
5. **`mission_id`** is used only as a grouping key, never as a model input. Using it would let a model memorise satellites instead of physics.
6. **Inferred dates** are split metadata only: never features, never used to identify objects.

## 4. Features (implemented in Phase 2)

There are 192 event-level features (`ml/feature_engineering/event_features.py`; dictionary in
`data/model_ready/esa/feature_dictionary.csv`), built only from input CDMs:

* **`last_*` (103):** every numeric column of the latest input CDM, plus the chaser type one-hot. Includes the 7 features from Uriot et al.
  The two raw covariance determinants are left out of the snapshot (values up to 6.7e46 overflow float32 in tree libraries); they enter as log10 in `hist_*`.
* **`hist_*` (75):** 9 series aggregated over the input history, each with first / last / mean / min / max / std / delta / slope per day. The series are `risk`, `max_risk_estimate`, and log10 of: `max_risk_scaling`, miss distance, Mahalanobis distance, both covariance determinants, and chaser along-track sigma. Plus `c_obs_used`, share of CDMs at the floor, share above −6, and the last change in risk.
* **`seq_*` (4):** number of input CDMs, first `time_to_tca`, span, and mean gap.
* **`phys_*` (5):** dilution flag (Mahalanobis < 0.01), gap between max-risk and risk, combined object size, latest risk at floor, latest risk above threshold.
* **`miss_*` (5):** indicators for the structural missing blocks.
  * The velocity-covariance indicator is a proxy for the pre-2016 CDM format (*era*). Watch its importance under S4.

**Missing data.** NaN is kept: LightGBM handles it natively. Linear models get fold-fitted imputation plus the indicators (Phase 3), and sequence models get masks (Phase 4). The long-format input sequences are in `sequences.parquet`.

## 5. Models and evaluation

**Implemented in Phase 3** (`ml/baselines/`, `ml/evaluation/`; results in `research/baseline_report.md`):

* **Shared protocol** (`ml/evaluation/protocol.py`). Every classifier produces a raw score. For each outer training fold:
  * inner 3-fold grouped out-of-fold scores are produced on the training data;
  * an isotonic calibrator and an F2-maximising decision threshold are fitted on those scores only;
  * the model is then refitted on the full training fold.

  Test folds never influence calibration, thresholds or hyperparameters, which are fixed a priori in `configs/baselines.yaml`.
* **Metric implementation validated:** the competition loss of LRP on the official test set reproduces the published 0.694 (asserted in `tests/test_metrics_protocol.py`).
* **Paired comparisons:** model − LRP on the same events, with a 95% cluster bootstrap over chaser groups (1,000 resamples).

**Implemented in Phase 4** (`ml/deep_learning/`; results in `research/sequence_report.md`):

* **Models.** GRU, LSTM and TCN read the padded, masked sequence of input CDMs. They are trained under the same protocol
  (calibration and threshold from inner out-of-fold scores, then a refit), with settings fixed a priori in
  `configs/sequence_models.yaml`.
* **Training objective.** Each network has two heads, a high-risk logit and the `delta` regression target, trained with
  BCE plus 0.5 × Huber.
* **Result.**
  * All three are significantly worse than LRP and LightGBM on S2, on both F2 and PR-AUC.
  * By the rule fixed in `literature_review.md`, the TCN-Transformer is therefore not justified, and it was not built.
  * LightGBM stays the primary model.

**Metrics and reporting** (all phases):

* **Classification metrics:** precision, recall, F1, **F₂**, PR-AUC, confusion matrix, Brier score, calibration curve.
* **Regression metrics:** MAE, RMSE, MAE on log10 Pc (all events / non-floor / high-risk), MSE_HR, competition loss.
* **Operational metrics:** missed high-risk events, false alarms, recommendation counts per category.
* **All results in one place:** `research/evaluation_report.md` (generated by `python -m ml.evaluation.report_evaluation`).
* **Reporting:** every result is reported against LRP as a paired difference with a bootstrap 95% CI. No accuracy-only reporting.
* **Reproducibility:** fixed seeds and MLflow tracking. The deployed package (`ml/serving/package.py`) saves every
  fitted component with its version metadata in one file: preprocessing, calibrator, threshold, conformal quantiles,
  OOD ranges and policy settings.

## 6. Confidence, uncertainty and decisions (implemented in Phase 5)

Implemented in `ml/explainability/`, `ml/decision_policy/` and `ml/serving/package.py`, with the settings in
`configs/uncertainty.yaml`. Results are in `research/uncertainty_report.md`. Four quantities are kept separate:

1. **Predicted final log10 Pc**: the median (quantile 0.5) of the `delta` target on the clipped scale, shifted back by
   the latest input risk.
2. **P(high-risk class)**: LightGBM, isotonic-calibrated on inner grouped out-of-fold scores, with an F2-maximising alarm
   threshold.
   * It is checked with Brier score and expected calibration error.
   * The reliability diagrams of the same classifier family are in `baseline_report.md`.
3. **Model uncertainty**: conformalised quantile regression (CQR; Romano, Patterson & Candès 2019).
   * **Intervals:** 90%, from LightGBM quantiles 0.05 and 0.95 of the `delta` target.
   * **Conformity scores:** 5-fold grouped cross-fitting on the training data.
   * **Mondrian bins** on the latest input risk: floor, (−10, −8), [−8, −6), [−6, −4), ≥ −4. A single global quantile
     would be ≈ 0, because most targets sit at the floor and are predicted exactly.
   * **Small bins:** a bin with fewer than 50 calibration events is pooled with its neighbours.
   * **Guarantee:** coverage holds only under exchangeability (S2). S1 and S4 measure robustness to shift.
   * **Not built:** the ensemble spread proposed in Phase 1. The conformal interval is the only uncertainty measure.
4. **Recommendation**: produced by the policy below.

**Out-of-distribution check.** An input counts as OOD when either:

* any of 9 physical features lies outside the training [0.001, 0.999] quantile range, or
* more than 60% of the features are missing.

**Decision policy** (`ml/decision_policy/policy.py`). It uses the 90% interval [*L*, *U*] and the manoeuvre threshold
*τ* = −6:

* **MANOEUVRE**: *L* ≥ *τ*
* **NO-MANOEUVRE**: *U* < *τ*
* **REVIEW REQUIRED**: the interval straddles *τ*

Two escalations turn a recommendation into REVIEW REQUIRED (both on, both configurable):

* the input is out of distribution;
* the calibrated classifier raises an alarm on an event the interval would dismiss.

**Outcome.** At α = 0.1 no event reaches MANOEUVRE, because the lower bound of every interval lies below *τ*. The
policy therefore works as triage: REVIEW REQUIRED vs NO-MANOEUVRE. The report gives the review load and the high-risk
events dismissed without review, and compares them with the two-way LRP rule.

**Explanations.** TreeSHAP contributions (LightGBM `pred_contrib`) explain the classifier's raw log-odds score; the
isotonic calibration is monotone in that score. The API serves the top 10 per event and the dashboard shows them.

This is research decision support, not an operational manoeuvre command.

## 7. Phase 2 investigations (resolved; evidence in `research/model_ready_report.md`)

1. **Space-weather dating works for ~69% of events (2015–2018).**
   * ESA `SSN` and `AP` equal CelesTrak `ISN` and `AP_AVG` on the CDM creation day; `F10` matches within ~1 unit.
   * Sequence matching dates 10,491 of 15,321 events.
   * Independent validation: ESA `F3M` matches the trailing 81-day F10.7 (95% within 2 units), and the CDM format change shows up as a single step in early 2016.
   * 2019 cannot be dated reliably. The cause is unverified, so it is documented as a limitation.
2. **The −14 spike is consistent with the dilution regime** (huge covariance; Pc driven by object size). It is characterised and flagged (`phys_diluted`), not removed. It is not proven to be the only cause.
3. **The 9 `risk` > `max_risk_estimate` CDMs** have scaling near 1, i.e. numerical tolerance. Kept.
4. **The velocity-covariance block** is a CDM format change in early 2016 (1,901 events fully missing, 27 partial). Handled with indicators.
5. **New finding: repeated encounters with the same chaser.** Handled by group splits (§3).
