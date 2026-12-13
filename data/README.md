# Data directory (contents are git-ignored)

| Folder | Contents | Produced by |
|---|---|---|
| `raw/esa_kelvins/` | Original Zenodo archive (never modified), extracted CSVs, `SOURCE.json` provenance | `python -m ml.data_processing.download` |
| `processed/esa/` | Typed Parquet copies (no cleaning), `manifest.json`, `report_stats.json` | `python -m ml.data_processing.ingest`, `... .report` |
| `model_ready/esa/` | `events` (targets, eligibility, inferred dates, chaser groups), `features` (192, input CDMs only), `sequences`, `splits` (S1–S4), `feature_dictionary.csv`, `manifest.json` | `python -m ml.feature_engineering.build` |
| `external/celestrak_space_weather/` | CelesTrak `SW-All.csv` + `SOURCE.json` (sha256); used **only** to date events for the chronological split | downloaded by the build |
| `external/` (other) | Optional supplementary sources (SOCRATES, Mendeley, TraCSS) | Manual / future scripts |
| `experiments/phase3`, `phase4`, `phase5` | Per-fold predictions, metrics, paired comparisons, policy and SHAP tables, `run_meta.json`; read by the reports and the dashboard's Models page | `python -m ml.baselines.run`, `ml.deep_learning.run`, `ml.explainability.run` |
| `app/` | `sw5.sqlite`: the API's local database (events, CDMs, model versions, predictions, explanations, reviews). Docker deployments use PostgreSQL instead | `python -m backend.app.cli bootstrap` |

The ESA dataset is CC-BY-4.0 (DOI 10.5281/zenodo.4463683); cite it when sharing results.
Never place restricted data (e.g. Space-Track) anywhere it could be committed or served publicly.
