# SW-5 — Satellite Collision Risk Predictor

A research-oriented, explainable system for predicting the **final estimated probability of collision (Pc)** of a
satellite conjunction from Conjunction Data Messages (CDMs) received **at least 2 days before the time of closest
approach (TCA)**. It is built on the ESA Collision Avoidance Challenge dataset.

> **Scope and disclaimer.** SW-5 predicts ESA's *final self-computed Pc estimate*, not whether a physical collision
> will occur. It is a research and decision-support prototype. It is **not** certified or operationally validated,
> and it cannot issue manoeuvre commands. Real collision-avoidance decisions need operational expertise and
> mission-specific constraints.

## Status

| Phase | Deliverable | Status |
|---|---|---|
| 1 | Research, data acquisition, ingestion pipeline, dataset report | ✅ done |
| 2 | Event-level features, targets, leakage-safe splits (incl. chronological), model-ready report | ✅ done |
| 3 | Baselines (LRP, logistic regression, random forest, LightGBM), baseline report | ✅ done |
| 4 | Sequence models (GRU, LSTM, TCN) under the same protocol, sequence report | ✅ done |
| 5 | SHAP explanations, calibration, conformal intervals, out-of-distribution check, three-way decision policy, deployable model package | ✅ done |
| 6 | Risk-history charts, SGP4 orbital engine, CesiumJS orbit view (explicit "no orbit data" for anonymised ESA events) | ✅ done |
| 7 | Database (6 tables, PostgreSQL or SQLite), FastAPI, React dashboard (6 pages) | ✅ done |
| 8 | Integration tests, Docker / docker-compose, GitHub Actions CI, deployment guide | ✅ done |

What the experiments found (numbers in the generated reports below):

* The **LRP baseline** (the latest risk ≥ −6) is hard to beat. Our implementation reproduces its published competition loss (0.694). No learned classifier beats it on F2 by a significant margin.
* **Sequence models** (GRU, LSTM, TCN) are significantly *worse* than both LRP and LightGBM. Under the rule fixed in advance, the TCN-Transformer was therefore not built.
* The **deployed package** has these parts:
  * a calibrated LightGBM probability;
  * a 90% conformal interval on the final log10 Pc, which reaches at least its nominal coverage on the exchangeable split (S2);
  * a policy that works as **triage**: REVIEW REQUIRED vs NO-MANOEUVRE. At this confidence level no event reaches MANOEUVRE.

See [docs/architecture.md](docs/architecture.md) for the full checklist.

## Key documents

* [research/literature_review.md](research/literature_review.md): the 4 papers, what is verified vs reported, and the technique choices.
* [research/dataset_suitability.md](research/dataset_suitability.md): the 6 candidate data sources (access, licensing, suitability).
* [research/methodology.md](research/methodology.md): targets, splits, leakage rules, metrics, uncertainty and the decision policy.
* Reports **auto-generated** from data by code (never edited by hand):
  * [research/dataset_report.md](research/dataset_report.md): facts about the ESA data (counts, floor, class balance, checks).
  * [research/model_ready_report.md](research/model_ready_report.md), Phase 2: investigations, event dating, splits, features, leakage guarantees.
  * [research/baseline_report.md](research/baseline_report.md), Phase 3: LRP vs logistic regression, random forest and LightGBM on S1–S4.
  * [research/sequence_report.md](research/sequence_report.md), Phase 4: GRU / LSTM / TCN vs LRP and LightGBM, and the TCN-Transformer decision.
  * [research/uncertainty_report.md](research/uncertainty_report.md), Phase 5: calibration, interval coverage, policy outcomes, SHAP.

## Quickstart (Windows PowerShell)

Requires Python ≥ 3.11 (developed on 3.13) and, for the dashboard, Node 22.12+ or 24+ (developed on 24). The virtual
environment lives outside OneDrive so it is not synced.

```powershell
python -m venv "$HOME\.venvs\sw5"
& "$HOME\.venvs\sw5\Scripts\Activate.ps1"
pip install -e ".[ml,dl,orbital,api,dev]"
```

Extras:

| extra | what it adds |
|---|---|
| `ml` | experiments and reports |
| `dl` | PyTorch, for Phase 4 |
| `orbital` | SGP4 |
| `api` | FastAPI and the database drivers |
| `serve` | only the model libraries the API needs |

On Linux, install the CPU build of PyTorch first (`pip install torch --index-url https://download.pytorch.org/whl/cpu`). Otherwise pip downloads the CUDA build. For Linux/macOS, create the environment with
`python3 -m venv ~/.venvs/sw5 && source ~/.venvs/sw5/bin/activate`; the other commands are the same.

### 1. Data (Phases 1–2)

Each step is idempotent:

```powershell
python -m ml.data_processing.download    # ~221 MB from Zenodo, MD5-verified, extracted to data/raw
python -m ml.data_processing.ingest      # validated Parquet copies in data/processed/esa
python -m ml.data_processing.report      # regenerates research/dataset_report.md + figures
python -m ml.feature_engineering.build   # data/model_ready/esa: events, features, sequences, splits (~1 min)
python -m ml.feature_engineering.report  # regenerates research/model_ready_report.md
```

The feature build downloads the public CelesTrak space-weather file, which is used only to date events.

### 2. Experiments (Phases 3–5)

Run them in this order: Phase 4 compares against the Phase 3 LightGBM predictions of the same folds. Outputs go to
`data/experiments/phase{3,4,5}` (git-ignored) and runs are tracked in MLflow.

```powershell
python -m ml.baselines.run                 # LRP, logistic regression, random forest, LightGBM (~15 min on a laptop CPU)
python -m ml.evaluation.report_phase3      # research/baseline_report.md
python -m ml.deep_learning.run             # GRU, LSTM, TCN (~45 min on CPU)
python -m ml.deep_learning.report_phase4   # research/sequence_report.md
python -m ml.explainability.run            # the full package per outer fold (~7 min)
python -m ml.explainability.report_phase5  # research/uncertainty_report.md
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db   # optional: browse runs at http://127.0.0.1:5000
```

### 3. Model package, database and API (Phases 5–7)

```powershell
python -m ml.serving.train_final           # fits the package on all eligible events -> ml/saved_models/<version>/ + LATEST
python -m backend.app.cli bootstrap        # SQLite at data/app/sw5.sqlite: loads the ESA events and scores them (3-6 min)
uvicorn backend.app.main:create_app --factory --reload   # http://127.0.0.1:8000, interactive docs at /api/docs
```

`bootstrap` scores every eligible event **out of fold**: 5 fold packages, each of which never saw the events it scores. The
dashboard's held-out tables therefore show honest numbers.

* Events with input CDMs but no valid label are scored by the deployed package, and labelled as such.
* Events with no CDM before the cutoff cannot be scored.

Other commands:

* `init-db`, `load-esa`, `score-esa [--mode deployed]`, `status`: run `python -m backend.app.cli --help` for details.

### 4. Dashboard (Phase 7)

```powershell
cd frontend
npm install
npm run dev        # http://localhost:5173; /api is proxied to http://127.0.0.1:8000 (override with SW5_API_URL)
```

The dashboard has six pages:

| page | what it shows |
|---|---|
| **Overview** | held-out outcomes, the forecast distribution and the review queue |
| **Events** | a filterable list |
| **Event detail** | risk history with the forecast and its interval, SHAP explanation, the CDMs, reviews |
| **Predict** | score your own CDMs from a CSV/JSON upload or pasted JSON |
| **Models** | the package, held-out metrics, model comparisons with paired 95% CIs, feature importance |
| **Orbit lab** | screen two TLEs with SGP4 and see both orbits on a CesiumJS globe |

`npm run build` type-checks and writes `frontend/dist`.

> **OneDrive:** `node_modules` holds tens of thousands of small files, and OneDrive syncing them makes `npm install` slow
> and can lock files mid-install. Pause syncing while installing, or work on a copy of `frontend/` outside OneDrive.

### Tests

```powershell
pytest -q    # unit + integration tests; real-data checks skip themselves when data/ is absent
```

The PostgreSQL integration test runs only when `SW5_TEST_DATABASE_URL` points to a **disposable** database, because it
drops and recreates the tables. An example value: `postgresql+psycopg://sw5:sw5@localhost:5432/sw5_test`.

## Deployment (Docker)

`docker-compose.yml` runs three containers:

| service | image | role |
|---|---|---|
| `db` | PostgreSQL 18 | the database |
| `api` | FastAPI with uvicorn | the API |
| `web` | nginx | serves the dashboard and proxies `/api` to the API |

Only `web` publishes a port. The images contain code only. The ESA data and the model package are produced locally (steps 1
and 3 above) and mounted **read-only**:

* `./data` → `/app/data`: needs `data/processed/esa` and `data/model_ready/esa`. Add `data/experiments` for the Models page.
* `./ml/saved_models` → `/app/ml/saved_models`: needs the package written by `python -m ml.serving.train_final`.

```powershell
Copy-Item .env.example .env      # then edit .env: set POSTGRES_PASSWORD and SW5_API_KEY (see the notes in the file)
docker compose up -d --build
docker compose run --rm api python -m backend.app.cli bootstrap    # first run only: load + score the ESA events (3-6 min)
```

Then open <http://localhost:8080> (`SW5_WEB_PORT`); the API docs are at <http://localhost:8080/api/docs>.

By default, `bootstrap` and `score-esa` refit the model for each cross-validation fold inside the `api` container, on at
most 2 threads (`LOKY_MAX_CPU_COUNT` in `.env`). Inside Docker, LightGBM on every thread can take minutes per fit
instead of seconds on laptop CPUs that mix performance and efficiency cores. On a workstation, raise the limit to the
number of cores.

| task | command |
|---|---|
| logs | `docker compose logs -f api` |
| row counts | `docker compose run --rm api python -m backend.app.cli status` |
| new model | run `python -m ml.serving.train_final` locally, then `docker compose restart api` (or pin a version with `SW5_MODEL_VERSION`); rescore with `docker compose run --rm api python -m backend.app.cli score-esa` |
| backup | `docker compose exec db pg_dump -U sw5 -Fc -f /tmp/sw5.dump sw5`, then `docker compose cp db:/tmp/sw5.dump .` |
| stop | `docker compose down` keeps the `pgdata` volume. `docker compose down -v` **deletes** the database |

The API loads the model package on first use and keeps it in memory, which is why a new package needs a restart.

**Security notes**

* **Set `SW5_API_KEY`.** Without it, the write endpoints (saving a prediction, adding a review) accept anyone. With it,
  they need an `X-API-Key` header. The dashboard asks for the key once and keeps it in the browser tab's session storage.
  Read endpoints are always open: keep the stack on a trusted network, or put it behind an authenticating, TLS-terminating
  reverse proxy. The compose stack itself serves plain HTTP.
* **Model packages are pickles** (joblib). Only load packages you produced yourself.
* **Keep library versions in step.** A package must be loaded with the library versions that saved it.
  `docker/requirements-api.txt` pins them for the image, and a test fails when the pins differ from your environment. After
  upgrading numpy, pandas, SciPy, scikit-learn, LightGBM or joblib, retrain and update the pins.
* **Nothing private goes into the images.** Data, model packages and `.env` are excluded by `.dockerignore`. Restricted
  sources (e.g. Space-Track) must never be mounted into a deployment that others can reach. The Orbit lab only uses the
  TLEs a user pastes in and stores nothing.

## Continuous integration

[.github/workflows/ci.yml](.github/workflows/ci.yml) runs on pushes to `main` and on pull requests. It has three jobs:

1. **Python tests.** The full suite runs, including the API on a PostgreSQL service container. It uses the serving
   libraries pinned like the API image and CPU PyTorch. The ESA data is not in the repository, so `realdata` tests skip.
2. **Dashboard.** `npm ci`, then the type-check and production build.
3. **Container images.** The workflow validates the compose file and builds both images. It then smoke-tests the API
   image: with no model mounted, health must report `degraded` and the orbital endpoint must answer.

## Project layout

```
configs/              data.yaml (sources, checksums, scientific constants) · baselines · sequence_models · uncertainty
ml/
  config.py           typed config (Pydantic)
  data_processing/    download · ingest · schema · events · quality · linkage · dating · splits · report
  feature_engineering/  event-level features, targets, sequences (Phase 2)
  baselines/ evaluation/  LRP, classical models, metrics, leakage-safe protocol, paired bootstrap (Phase 3)
  deep_learning/      GRU / LSTM / TCN, padded + masked sequences (Phase 4)
  explainability/     TreeSHAP, conformalised quantile regression, Phase 5 evaluation
  decision_policy/    out-of-distribution check and the three-way policy (Phase 5)
  serving/            the deployable model package and train_final (Phase 5)
  visualisation/      risk-history figures (Phase 6)
orbital_engine/       TLE parsing, SGP4 propagation, frames, close-approach screening, Pc (Phase 6)
backend/app/          FastAPI app: settings, SQLAlchemy models (6 tables), routers, services, admin CLI (Phase 7)
frontend/             React + TypeScript + Vite + Tailwind dashboard, Plotly charts, CesiumJS globe (Phase 7)
docker/               Dockerfiles, nginx.conf, the API image's pinned requirements (Phase 8)
data/                 raw / processed / model_ready / experiments / app  (git-ignored, see data/README.md)
research/             literature review, methodology, generated reports, figures
tests/                pytest suite (unit, real-data, API, integration)
```

## Data and licensing

* **ESA Kelvins Collision Avoidance Challenge dataset.** © ESA, CC-BY-4.0, [doi:10.5281/zenodo.4463683](https://doi.org/10.5281/zenodo.4463683).
  Uriot et al., *Spacecraft collision avoidance challenge: design and results of a machine learning competition*,
  Astrodynamics 6:121–140 (2021), doi:10.1007/s42064-021-0101-5.
* Data files are never committed. Restricted sources (e.g. Space-Track) must stay local and must not be redistributed.
