# SW-5 Architecture and Implementation Checklist

## Design principles

1. **Scientific engine first.** `ml/` and `orbital_engine/` are plain Python packages with no web or database dependencies. The API and UI only *call* them.
2. **Data lineage is explicit.**
   * `data/raw` holds untouched downloads plus `SOURCE.json`.
   * `data/processed` holds a typed Parquet copy, a manifest and the report stats.
   * `data/model_ready` holds event-level features and targets from Phase 2.
   * Each step is a CLI (`python -m ml.data_processing.<step>`) and is idempotent.
3. **Config over constants.** Cutoff, thresholds and floor are set in `configs/data.yaml`, validated with Pydantic.
4. **Fail loudly.** Schema, ordering and checksum violations raise exceptions; nothing is silently dropped or imputed.
5. **Scientific claims are generated, not typed.** Reports are produced from data by code, with PASS/WARN/FAIL statuses.

## Component map

```
            configs/data.yaml
                   │
 Zenodo ──► ml/data_processing/download ──► data/raw/esa_kelvins (zip, extracted CSVs, SOURCE.json)
                   │
           ml/data_processing/ingest   ──► data/processed/esa/*.parquet + manifest.json
                   │
     schema · events · quality · linkage   (pure, unit-tested functions)
                   │
           ml/data_processing/report   ──► research/dataset_report.md + figures/
                   │
   [Phase 2] ml/feature_engineering    ──► data/model_ready/*.parquet (event-level X, y, split ids)
                   │
   [Phase 3-4] ml/baselines · ml/deep_learning · ml/evaluation  ──► data/experiments/phase3-4, MLflow runs
                   │
   [Phase 5] ml/explainability (SHAP, conformal) · ml/decision_policy (OOD, policy) ──► data/experiments/phase5
             ml/serving (package, train_final)  ──► ml/saved_models/<version>/ + LATEST
                   │
   [Phase 7] backend/app (FastAPI + PostgreSQL or SQLite, admin CLI) ──► frontend (React + TS + Vite + Tailwind, Plotly, CesiumJS)
                   ▲
   [Phase 6] orbital_engine (SGP4 for NORAD-identified supplementary data only; never fabricates ESA orbits)

   [Phase 8] docker-compose: db (PostgreSQL) · api (code only; data + models mounted read-only) · web (nginx: dashboard + /api proxy)
```

## Implementation checklist

### Phase 1 — Research and data acquisition ✅

- [x] Inspect environment.
  * Python 3.13 venv at `%USERPROFILE%\.venvs\sw5`, kept outside OneDrive so it isn't synced.
  * Node 24 and Docker 29 are installed. No CUDA GPU, so models run on CPU.
- [x] Verify all 4 papers and all 6 data sources (`research/literature_review.md`, `research/dataset_suitability.md`).
- [x] Reproducible, checksum-verified ESA download (`ml/data_processing/download.py`).
- [x] Typed, validated Parquet ingestion with provenance (`ml/data_processing/ingest.py`).
- [x] Schema for all 103 columns with units; inferred units verified numerically (`schema.py`, `quality.py`).
- [x] Event structure, cutoff and eligibility logic with leakage guards (`events.py`).
- [x] Cross-file linkage: raw dump = train ∪ test, no overlap (`linkage.py`).
- [x] Generated dataset report with figures (`report.py` → `research/dataset_report.md`).
- [x] Tests: 29 passing (schema, events/leakage, quality, I/O safety, real-data counts vs the published paper).

### Phase 2 — Data processing ✅

- [x] Space-weather dating (`ml/data_processing/dating.py`): 68.5% of events dated, independently validated → S4 built for 2016–2018.
- [x] Investigated the −14 spike (dilution regime), the max-risk anomalies (tolerance), and the velocity-covariance block (2016 format change).
- [x] Found and handled repeated same-chaser encounters (union-find chaser groups).
- [x] Event-level features: 192 features from input CDMs only (`ml/feature_engineering/event_features.py`); long-format sequences for Phase 4.
- [x] Targets (`y_log10_pc`, `y_high_risk`, `y_at_floor`) and splits S1–S4 (`ml/data_processing/splits.py`), built by `ml/feature_engineering/build.py`.
- [x] Leakage tests: perturbation invariance (verified against an injected leak), split invariants, and a build-time cross-check of test vs raw. 40 tests passing.
- [x] Generated report: `research/model_ready_report.md`.

### Phase 3 — Baselines ✅

- [x] LRP (+ calibrated variant), logistic regression, random forest, LightGBM (classification + regression on raw / clip / delta targets).
- [x] Evaluation module (`ml/evaluation/`: metrics, leakage-safe protocol, paired cluster bootstrap vs LRP), MLflow tracking.
- [x] Baseline comparison report (`research/baseline_report.md`, 34 outer folds). LRP reproduces the published 0.694; no learned
  classifier beats LRP on F2 with a significant margin.

### Phase 4 — Sequence models ✅

- [x] Padded, masked sequence dataset (`ml/deep_learning/sequences.py`).
  * Every input CDM is used: up to 17 steps × 109 step features.
  * Standardisation is fitted on training folds only. Padding never reaches the output (tested for each architecture).
- [x] GRU, LSTM, TCN (`networks.py`), each with two heads: a high-risk logit and the `delta` regression target.
  * Trained under the Phase 3 protocol (`run.py`), with settings fixed a priori in `configs/sequence_models.yaml`.
- [x] Advanced comparison report (`research/sequence_report.md`, S1 + S2, paired cluster bootstrap):
  * all three are significantly worse than LRP and LightGBM on F2 and PR-AUC;
  * so, by the rule fixed in advance, the TCN-Transformer is not justified and was not built.

### Phase 5 — Explainability, calibration, uncertainty, decision policy ✅

- [x] Deployable package (`ml/serving/package.py`). Its parts:
  * **Classifier:** calibrated LightGBM (isotonic, F2 threshold from inner grouped out-of-fold scores).
  * **Intervals:** conformalised quantile regression, 90%, with Mondrian bins on the latest input risk. Small bins are pooled with their neighbours.
  * **OOD check:** a range check.
  * **Policy:** the three-way policy with escalation to REVIEW (`ml/decision_policy/`).
  * **Explanations:** TreeSHAP contributions.
- [x] Per-fold evaluation on S1, S2, S4 (`ml/explainability/run.py`) → `research/uncertainty_report.md`:
  * calibration (Brier, ECE); reliability diagrams are in the Phase 3 report;
  * coverage per risk bin;
  * policy outcomes vs the LRP rule;
  * SHAP importance;
  * example risk histories.
- [x] `python -m ml.serving.train_final`: the same package fitted on all eligible events, with its held-out results stored in the metadata.

### Phase 6 — Scientific visualisation ✅

- [x] Risk-history charts, in two places:
  * `ml/visualisation/risk_history.py` (report figures);
  * the dashboard's interactive chart: input CDMs, the 2-day cutoff, later CDMs, the final CDM, the forecast with its interval, and the threshold.
- [x] SGP4 module for TLE-based supplementary data (`orbital_engine/`). It covers:
  * TLE parsing with checksums;
  * SGP4 propagation, checked against the published verification values;
  * TEME → Earth-fixed / geodetic / RTN frames;
  * close-approach screening;
  * Pc under an assumed covariance, plus the isotropic maximum.
- [x] CesiumJS globe in the dashboard's Orbit lab for user-supplied TLEs.
  * Anonymised ESA events show an explicit "no orbit data" notice; orbits are never reconstructed.

### Phase 7 — Full stack ✅

- [x] Database schema (`backend/app/models.py`).
  * Six tables: events, cdms, model_versions, predictions, explanations, reviews.
  * PostgreSQL in deployment; SQLite for local work.
- [x] FastAPI (`backend/app/`).
  * 13 endpoints under `/api` with Pydantic schemas, an optional API key on writes, and OpenAPI docs at `/api/docs`.
  * The admin CLI loads the ESA events and scores them out of fold.
- [x] React dashboard (`frontend/`) with six pages: Overview, Events, Event detail, Predict, Models, Orbit lab.
  * Light and dark themes.
  * Pages are loaded on demand, so the Plotly and Cesium bundles load only on the pages that use them.

### Phase 8 — Testing and deployment ✅

- [x] Integration tests (`tests/test_integration.py`):
  * the CLI bootstrap, then an API built only from environment variables;
  * PostgreSQL end to end (runs in CI);
  * the dashboard client calls only existing routes;
  * the deployment files agree with each other;
  * the image pins match the installed model libraries.
- [x] Docker:
  * `docker/backend.Dockerfile`: non-root, with a healthcheck;
  * `docker/frontend.Dockerfile`: nginx with SPA routing and the `/api` proxy;
  * `docker-compose.yml`: PostgreSQL, API, web; data and models mounted read-only.
- [x] GitHub Actions CI (`.github/workflows/ci.yml`): tests with a PostgreSQL service, the dashboard build, image builds and an API smoke test.
- [x] README quickstart and deployment guide.
