# SW-5 Literature Review

*Phase 1 deliverable. Scope: which techniques are appropriate for predicting the final CDM collision probability
(Pc) from CDMs received ≥ 2 days before TCA, and why.*

**Evidence labels used below**

* **[verified]** — reproduced by our own code on the ESA data (see `research/dataset_report.md`, `tests/test_real_data.py`).
* **[reported]** — stated by the authors; we have **not** reproduced it.
* **[read]** — taken from text we accessed directly (full text, slides or official documentation).

We have **not** re-run any published experiment. All model scores quoted here are the authors' numbers and are
not comparable across papers that use different data, targets or metrics.

---

## Paper 1 — Uriot et al., *Spacecraft collision avoidance challenge: design and results of a machine learning competition*

*Astrodynamics* 6:121–140, published online 7 April 2021, doi:[10.1007/s42064-021-0101-5](https://doi.org/10.1007/s42064-021-0101-5)
(open access, CC-BY 4.0; preprint [arXiv:2008.03069](https://arxiv.org/abs/2008.03069)). Read via the arXiv HTML version.

**Dataset construction**

* 15,321 events and 199,082 CDMs from ESA's Space Debris Office, 2015–2019 **[verified]**.
* Events were kept only if their theoretical maximum Pc exceeded 10⁻¹⁵, and anomalous entries were removed **[reported]**.
* The test set needed ≥ 2 CDMs, a last CDM within 1 day of TCA and a first CDM ≥ 2 days before TCA. CDMs within 2 days of TCA were removed from test inputs **[reported]**.
  That these rules hold in the released files is **[verified]**: test-input `time_to_tca` ≥ 2.0002 d, and final-CDM `time_to_tca` ≤ 0.977 d.
* The split is **not random**: eligible high-risk events were deliberately placed in test, 150 in test vs 66 in train **[verified]**.

**Target, threshold and metric**

* Target: the log10 risk of the event's last CDM **[read]**.
* High risk: log10 Pc ≥ −6, one order of magnitude below the commonly used 10⁻⁵ reaction level **[reported]**.
* Loss: L = MSE_HR / F₂ **[read]** ([Kelvins scoring page](https://kelvins.esa.int/collision-avoidance-challenge/scoring/)).
  MSE_HR is computed only over truly high-risk events. F₂ (β = 2) weights recall above precision.
* Low-risk predictions were clipped to −6.001 **[reported]**.

**Results and lessons** (all **[reported]**)

* The naive *Latest Risk Prediction* (LRP) baseline scored L = 0.694. Only 12 of 97 teams beat it. The winner (sesc, 0.556) used a hand-tuned cascade of rules around the latest risk.
* The 3rd-placed team (Magpies, 0.585) used a Manhattan-LSTM on 7 features: `time_to_tca`, `max_risk_estimate`, `max_risk_scaling`, `mahalanobis_distance`, `miss_distance`, `c_position_covariance_det`, `c_obs_used`.
* A post-competition LightGBM predicting the *change* from the latest risk ranked `risk`, `max_risk_scaling` and `mahalanobis_distance` as most relevant. It improved mean F₂ over LRP by only ~1.27% across 504 cross-validation splits.
* Train and test distributions differ. F₂ was negatively correlated between train and test across submissions, which the authors read as overfitting.

**Implications for SW-5**

* LRP is the baseline every model must beat. Gains over it are expected to be small, so comparisons need many resampled splits and confidence intervals, not a single test score.
* With 66 high-risk training events, any single split is statistically fragile.

## Paper 2 — Tulczyjew, Myller, Kawulok, Kostrzewa, Nalepa, *Predicting risk of satellite collisions using machine learning*

*Journal of Space Safety Engineering* 8(4):339–344, December 2021, doi:[10.1016/j.jsse.2021.09.001](https://doi.org/10.1016/j.jsse.2021.09.001)
(metadata verified via Crossref).

**Access limitation:** the journal full text is paywalled and we could not access it. What follows comes from the same
team's openly available presentation at ESA's AI for Collision Avoidance workshop (2021): *Machine learning-powered
algorithms for predicting the risk of satellite collisions*
([slides, PDF](https://conference.sdo.esoc.esa.int/proceedings/aicaw01/paper/4/aicaw01-paper4.pdf)) **[read]**.
Treat it as a proxy for the article, not the article itself.

All of the following are **[reported]**, as competition loss (lower is better):

* **RNN regressor** (whole event as a sequence; LSTM and GRU cells tried): best 1.337, with GRU.
* **Seq2seq GRU** (encoder on CDMs up to 2 d; the decoder rolls the risk forward to TCA; number of decoder steps set manually): best 1.999.
* **Non-sequential classifier + regressor:** the CDM closest to 2 d is the sample. An MLP classifies high risk, then a random forest regresses the value. Best 0.628, 7th place.
* Authors' conclusions: careful preprocessing is crucial, high-risk events are very scarce, more complex models simply overfitted, and "deep learning is not always the way to go".

**Implications for SW-5:** sequence models must be compared against non-sequential models under the same protocol.
The non-sequential approach (features from the latest eligible CDM) beat both of their RNN variants on this data.

## Paper 3 — Mashiku, Newman, Highsmith, *NASA CARA Compendium for AI and ML for Satellite Collision Avoidance*

AMOS Technical Conference 2025 ([PDF](https://amostech.com/TechnicalPapers/2025/ConjunctionRPO/Mashiku.pdf)), full text **[read]**.

* **Data:** more than 450,000 NASA CDMs, 2015–2018 (not the ESA data).
* **Methods tried:** supervised classifiers, hierarchical clustering / competitive networks, fuzzy inference systems, deep neural networks and LSTMs (with masking for variable-length CDM sequences).
* **Data scarcity:** high-risk events that persist to TCA are typically identified 3–4 days before TCA and have fewer than 7 CDMs. Many events identified early resolve themselves as covariances shrink.
* **Main findings:**
  * Event evolution is stochastic, so cases from the same baseline can evolve completely differently.
  * Class imbalance is severe.
  * Adding parameters beyond miss distance, Pc and geometry gave only marginal gains.
  * Covariance realism limits *any* risk method, including ML.
  * Black-box models lack the physical reasoning operators need.
* **Conclusion:** AI/ML "have not yet demonstrated sufficient reliability for operational collision avoidance decision making".
  They recommend uncertainty quantification, weighted losses for imbalance, explainable AI, hybrid physics + ML approaches,
  and using ML to *triage* which events deserve analyst attention rather than to make conclusive manoeuvre decisions.

**Implications for SW-5**

* Frame outputs as **decision support / triage** with a mandatory `REVIEW REQUIRED` outcome.
* Report uncertainty, explain each prediction (SHAP plus the physical drivers: miss distance, covariance and Pc history).
* Never claim operational readiness.

## Paper 4 — Tüylek Tok, Yağlıoğlu, Dağ, Kahya, *Early Prediction of Satellite Collision Probability Using a Hybrid TCN-Transformer Model for a CDM-Based Conjunction Analysis Framework*

[arXiv:2609.13191](https://arxiv.org/abs/2609.13191), v1 submitted 11 August 2026. **Preprint, not peer-reviewed.** Read via arXiv HTML.

* **Data:** CDMs analysed at TÜBİTAK UZAY, 1,075 LEO events split 856 / 86 / 133. Not the ESA dataset; the data and code are not stated to be public **[reported]**.
* **Target:** Pc of the **next** CDM update, i.e. one step ahead. This is not the final Pc at TCA, and there is no 2-day cutoff **[read]**.
* **Model:** a 4-layer TCN (64 channels, kernel 5, dilated causal convolutions) feeding a 2-layer Transformer encoder (d = 64, 4 heads), with Smooth-L1 regression from the last CDM's hidden state **[read]**.
* **Features:** selected using Unscented-Transform sensitivity analysis and PCA. Derived metrics cover relative motion, encounter geometry and covariance uncertainty **[reported]**.
* **Results:** event-level F₂ 0.79 on 133 test events, of which 16 are risky **[reported]**.
  * There are **no baselines** (no persistence, LSTM/GRU, TCN-only or gradient boosting) and no ablations.
  * Regression quality is shown only through selected per-event examples **[read]**.

**Implications for SW-5**

* The headline numbers cannot be compared with Papers 1–2, or with our task (different data, target, horizon and test size).
  With 16 positive test events, F₂ has a wide uncertainty band.
* The covariance- and geometry-derived features are worth testing in our feature engineering.
* A TCN-Transformer is a candidate **only** if simpler sequence models (GRU/LSTM/TCN) first show a real gain over
  LightGBM and LRP under our protocol.

## Supporting reference — CelesTrak SOCRATES `MAX_PROB`

The [SOCRATES format page](https://celestrak.org/SOCRATES/socrates-format.php) documents `MAX_PROB` as a *maximum*
probability **[read]**. It uses Alfano's method, an assumed fixed covariance shape (radial / in-track / cross-track
100 / 300 / 100 m axis ratio) and fixed spherical object radii, computed from GP/SupGP element sets propagated with SGP4.

It is an upper bound under stated assumptions, **not** the operational CDM Pc, so it must never be mixed with ESA `risk` as a label.

---

## Synthesis: what SW-5 will use, and why

| Technique | Use in SW-5 | Justification |
|---|---|---|
| Latest Risk Prediction (LRP), plus the clipped competition variant | **Mandatory baseline** | Only 12 of 97 competition teams beat it (P1). Every model is reported as a paired improvement over LRP. |
| LightGBM on event-level features (regression on final log10 Pc, or on Δ from latest; plus classification) | **Primary model** | Strongest documented ML approach on this data (P1). Native NaN handling (structural missing blocks, see dataset report §8), robust with few positives, TreeSHAP explanations. |
| Logistic regression, random forest | Reference models | Interpretable linear reference and a bagged non-linear reference (P2 used RF for regression). |
| GRU / LSTM with padding + masks | **Tested, not assumed better** | P2 and P3 report overfitting and poor generalisation with scarce positives. Adopted only if they beat LightGBM with confidence intervals that don't overlap. |
| TCN | Tested alongside GRU/LSTM | Same caveats. Causal convolutions suit short sequences (median 14 input CDMs, see dataset report). |
| TCN-Transformer | **Conditional** | Only evidence is a non-peer-reviewed preprint on different data and a different target (P4). Attempted only if TCN/RNN show gains. |
| Class weighting / focal loss; F₂, PR-AUC, recall at fixed false-alarm rate | Required | 0.8% high risk in eligible train events, 2.07% overall (verified). P1 metric is recall-weighted; P3 recommends weighted losses. |
| Probability calibration (isotonic/Platt on out-of-fold predictions) and conformal prediction intervals | Required for the decision policy | Uncalibrated scores must not be shown as confidence (P3: reliability and explainability). Conformal intervals give distribution-free coverage on the regression output. |
| SHAP | Required | P3: operators need to understand the basis of each assessment. |
| ML as triage, three-way policy (MANOEUVRE / NO-MANOEUVRE / REVIEW REQUIRED) | Required | P3: ML should flag events for analyst attention, not make conclusive decisions. |

## Open questions carried into Phase 2

*Update (Phase 2): questions 1 and 3 are resolved and question 4 is implemented; see `research/model_ready_report.md`.
Question 2 (floor handling) is decided experimentally in Phase 3.*

1. **Chronology.** No absolute timestamps exist. Daily space-weather tuples might allow approximate dating (dataset report §9). This needs validating before any "chronological split" claim.
2. **Floor handling.** 41% of CDMs and ~80% of final targets sit at the −30 sentinel. Regression has to handle this point mass explicitly, e.g. with a hurdle model, a clipped target or an evaluation restricted to the non-floor/high-risk subset.
3. **Secondary mode near log10 Pc ≈ −14.** About 675 raw events have a final risk in [−14.5, −13.5); see the final-risk figure. The cause is unknown and should not be guessed. Check whether it relates to a numerical floor in the Pc computation before engineering features around it.
4. **Statistical power.** 66 high-risk eligible training events (216 pooled). Use repeated event-grouped stratified CV with paired bootstrap confidence intervals.
