# SW-5 Dataset Suitability Report

*Phase 1 deliverable. Checked on 2026-11-13. "Verified" means we inspected the files or official pages ourselves;
anything we could not check is marked **not verified**. No external source has been merged with the ESA data.*

## Summary

| Source | Role in SW-5 | Why |
|---|---|---|
| **ESA Kelvins CAC** | **Training, validation, test (primary)** | Only source here with historical CDM *sequences* and final-risk labels, under an open licence |
| Space-Track | Not used (optional later, own account) | Login required; redistribution restricted; full CDM access depends on account type |
| CelesTrak SOCRATES | Supplementary analysis / visualisation | Public, NORAD-identified, but `MAX_PROB` is an assumption-based bound, not a CDM Pc |
| NOAA TraCSS CA verification set | Verifying `orbital_engine` screening code | Ephemerides + answer keys; no CDM time series or final-risk labels |
| Mendeley `conjunctions_data` | Supplementary (SGP4 tests, 3D visualisation) | TLEs + geometry for 10,960 events; no Pc, no covariance, no sequences |
| ESA DISCOSweb | Optional enrichment for NORAD-identified sources only | Login-gated; cannot be joined to anonymised ESA CDMs |
| CelesTrak space-weather history (`SW-All.csv`) | **Used in Phase 2 — dating only** | Public daily F10.7 / ISN / Ap; matched to ESA's per-CDM indices to infer event dates for the chronological split; never a model feature |

### G. CelesTrak space-weather history (added in Phase 2)

| Item | Value |
|---|---|
| Source | [celestrak.org/SpaceData/SW-All.csv](https://celestrak.org/SpaceData/SW-All.csv); sha256 and retrieval time are recorded in `data/external/celestrak_space_weather/SOURCE.json` |
| Contents | Daily records since 1957: Kp/Ap (incl. `AP_AVG`), international sunspot number `ISN`, observed/adjusted F10.7 and their 81-day centred/trailing means |
| Licence / terms | **Not verified** — publicly downloadable; check CelesTrak's terms before redistributing (we do not redistribute it) |
| Compatibility with ESA | Verified empirically: ESA `SSN`/`AP` = `ISN`/`AP_AVG` of the CDM creation day; ESA `F10` ≈ `F10.7_OBS` (±1); ESA `F3M` ≈ trailing 81-day mean (`research/model_ready_report.md` §3) |
| Use | Approximate TCA dating → split S4 only. Not merged as features, not used to identify objects |

## Details

### A. ESA Kelvins Collision Avoidance Challenge (primary)

| Item | Value |
|---|---|
| Source | [zenodo.org/records/4463683](https://zenodo.org/records/4463683), DOI 10.5281/zenodo.4463683; [feature docs](https://kelvins.esa.int/collision-avoidance-challenge/data/) |
| Licence / access | **CC-BY-4.0**, open download, no account (verified via Zenodo API) |
| File | `Collision Avoidance Challenge - Dataset.zip`, 221,128,642 bytes, MD5 `d19dc8875229f2f6893253c38adddc87` (verified) |
| Contents | `train_data.csv` (234 MB, inside `train_data.zip`), `test_data.csv` (35 MB), `test_data_private.csv` (3 MB, test labels), `raw_data_2015-2019.gz` (283 MB uncompressed) + column description |
| Records / events | train 162,634 / 13,154; test 24,484 / 2,167; test labels 2,167 / 2,167; raw 199,082 / 15,321 (verified) |
| Identifiable objects | **None** — objects are anonymised; 19 anonymised `mission_id`s for the ESA-supported targets; chaser only by `c_object_type` |
| Features | 103 per CDM (verified): geometry (RTN), per-object RTN covariance, orbit, OD quality, space weather, self-computed risk |
| Labels | `risk` = log10 Pc per CDM; target = risk of the final CDM; test targets released as `true_risk` (verified equal to raw final CDMs) |
| Time coverage | 2015–2019 per ESA; **no absolute timestamps** in the files, only `time_to_tca` (verified) |
| Sequences | Yes — 1 to many CDMs per event, ordered by strictly decreasing `time_to_tca` (verified) |
| Suitability | **Training, validation and test.** The raw dump equals train ∪ test (verified by fingerprint linkage), so it is not extra data |

### B. Space-Track.org

| Item | Value |
|---|---|
| Source | [space-track.org/documentation](https://www.space-track.org/documentation) (read) |
| Access | Personal account required; one account per user or entity |
| Rate limits | < 30 requests/min and < 300 requests/hour; some CDM queries stricter (e.g. 3/day for all-constellation CDM messages) |
| Redistribution | User agreement forbids transferring data without prior approval. Blanket approval exists for *basic SSA data* with citation; anything else needs an Orbital Data Request |
| CDM contents / history depth | **Not verified** — CDM API docs are behind login. Numeric RCS is shown as 0 for most users |
| Suitability | **Not used now.** Could later provide NORAD-identified CDMs for a user with their own account, kept local and never committed or published |

### C. CelesTrak SOCRATES

| Item | Value |
|---|---|
| Source | [celestrak.org/SOCRATES](https://celestrak.org/SOCRATES/), [format](https://celestrak.org/SOCRATES/socrates-format.php) (read) |
| Format | CSV, one row per predicted conjunction: `NORAD_CAT_ID_1/2`, `OBJECT_NAME_1/2`, `DSE_1/2` (days since element epoch), `TCA` (UTC), `TCA_RANGE` (km), `TCA_RELATIVE_SPEED` (km/s), `MAX_PROB`, `DILUTION` (km) |
| Method | NORAD GP/SupGP element sets + SGP4. `MAX_PROB` is Alfano's maximum probability, assuming fixed spherical radii and a fixed covariance shape |
| Labels / sequences | No CDM Pc and no CDM history; a screening snapshot per run |
| Licence / history | **Not verified** — terms of use and archive depth not checked; check before storing or redistributing |
| Suitability | **Supplementary only** (public geometry for visualisation and orbital-engine sanity checks). Never a label or a feature for the ESA model |

### D. NOAA TraCSS — Dataset for Conjunction Assessment Verification

| Item | Value |
|---|---|
| Source | [space.commerce.gov/dataset-for-conjunction-assessment-verification](https://space.commerce.gov/dataset-for-conjunction-assessment-verification/) (read) |
| Files | `AerospaceIVVDataset_20251009a.tar.gz` (20.73 GB ephemerides); CDM-results answer keys `IVV_Releasable_Dataset_Spherical_DefaultHBR.csv.gz` (198.8 MB) and `..._SFSH_DiscreteHBR.csv.gz` (62.4 MB); screening-volume map (145 KB); user guide PDF |
| Access / licence | Google Drive via a request form (Google account needed); **CC0-1.0** |
| Caveats | "Not evaluated (nor is it intended) for use in live operations"; "not completely comprehensive" |
| Suitability | **Independent verification of conjunction-screening code** (Phase 6). No CDM time series or final-risk labels, so not ML training data |

### E. Mendeley Data — `conjunctions_data` (Campiti, 2023)

| Item | Value |
|---|---|
| Source | [data.mendeley.com/datasets/yfcn6b52yz/1](https://data.mendeley.com/datasets/yfcn6b52yz/1), DOI 10.17632/yfcn6b52yz.1, published 17 Jan 2023 (read) |
| Licence | CC BY 4.0 |
| Records | 10,960 conjunction events of 2022 (Jan–Mar from archived SOCRATES reports provided by T. S. Kelso; 26 Apr–7 Jun scraped from SOCRATES) |
| Columns | `name_1/2`, `norad_1/2`, `TLE_1/2`, `prop_1/2` (TLE epoch to TCA, days), `min_range`, `rel_vel` |
| Labels / sequences | No collision probability, no covariance, **one row per event** (no message history) |
| File size / format | Excel; size **not verified** (file list not visible on the page) |
| Suitability | **Supplementary:** real TLEs → SGP4 propagation tests and *honest* 3D orbit visualisation of NORAD-identified pairs. Cannot validate the ESA final-risk model (different quantity, no labels) |

### F. ESA DISCOSweb

| Item | Value |
|---|---|
| Source | [discosweb.esoc.esa.int](https://discosweb.esoc.esa.int/) |
| Access | API docs and data require an ESA SDO login (verified: `/apidocs` redirects to the ESA SDO OAuth login) |
| Content / terms | Object metadata (mass, shape, dimensions) per ESA's description — **not verified** behind the login; terms of use to be checked after registration |
| Suitability | Optional enrichment **only** for NORAD-identified sources (SOCRATES, Mendeley). Cannot be joined to ESA Kelvins (anonymised) |

## Merge policy

No source is merged with the ESA data. Before any future merge, the following must be checked and documented in `research/methodology.md`:

* object identity
* units
* reference frames (RTN vs TEME vs J2000)
* probability definitions (CDM Pc vs `MAX_PROB`)
* hard-body-radius assumptions
* time systems (UTC epochs vs relative `time_to_tca`)

Restricted data (Space-Track) is never committed, uploaded or exposed by the API.
