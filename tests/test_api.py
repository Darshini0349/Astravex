"""REST API, database and ESA loading/scoring services (FastAPI TestClient, in-memory SQLite).

SYNTHETIC DATA NOTICE: the CDM histories built here are random toy data used ONLY to test software logic; the model
package fitted on them is meaningless. The last test (``realdata``) checks the API feature path against the real data.
"""
from __future__ import annotations

import copy
import os
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")
pytest.importorskip("sgp4")

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import func, select  # noqa: E402

from backend.app.db import Database  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from backend.app.models import CDM, Event, Explanation, Prediction  # noqa: E402
from backend.app.services import esa  # noqa: E402
from backend.app.services.cdm_input import NUMERIC_FIELDS, cdm_frame, event_features  # noqa: E402
from backend.app.services.model_service import ModelService  # noqa: E402
from backend.app.settings import Settings  # noqa: E402
from ml.config import load_config  # noqa: E402
from ml.data_processing.schema import EXPECTED_COLUMNS  # noqa: E402
from ml.explainability.run import load_uncertainty_config  # noqa: E402
from ml.feature_engineering.event_features import build_event_features  # noqa: E402
from ml.serving.package import fit_package  # noqa: E402
from orbital_engine.coordinate_frames import teme_to_ecef  # noqa: E402
from orbital_engine.propagation import Propagator, parse_tle  # noqa: E402
from orbital_engine.propagation.sgp4_propagator import julian_date_split  # noqa: E402
from orbital_engine.propagation.tle import checksum  # noqa: E402

CFG = load_config()
LGBM_SMALL = {"n_estimators": 40, "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 10, "verbose": -1,
              "n_jobs": 1}
MODEL_PARAMS = {"logistic_regression": {"C": 0.1, "max_iter": 200},
                "random_forest": {"n_estimators": 10, "min_samples_leaf": 3, "max_features": "sqrt", "n_jobs": 1},
                "lightgbm": LGBM_SMALL}


def small_ucfg() -> dict:
    u = copy.deepcopy(load_uncertainty_config())
    u["classifier"]["inner_folds"] = 3
    u["regression"].update(lightgbm=LGBM_SMALL, calibration_folds=3, min_bin_size=20)
    return u


def synthetic_history(n_events: int, seed: int, late: bool = True) -> tuple[pd.DataFrame, np.ndarray]:
    """Schema-complete CDM table (file order) and a final log10 Pc per event."""
    rng = np.random.default_rng(seed)
    rows, y = [], np.empty(n_events)
    for e in range(n_events):
        level, trend = rng.normal(-8.0, 2.5), rng.normal(0.0, 0.4)
        times = np.sort(rng.uniform(2.0, 7.0, rng.integers(2, 7)))[::-1]
        if late:
            times = np.r_[times, 1.2, 0.3]  # CDMs after the 2-day cutoff
        for t in times:
            row = {c: float(rng.lognormal()) for c in NUMERIC_FIELDS}
            row.update(event_id=e, mission_id=1 + e % 3, time_to_tca=float(t),
                       risk=float(min(level + trend * (7.0 - t) + rng.normal(0, 0.3), 0.0)),
                       c_object_type=str(rng.choice(["DEBRIS", "PAYLOAD"])))
            rows.append(row)
        y[e] = min(level + 7.0 * trend + rng.normal(0, 0.5), 0.0)
    df = pd.DataFrame(rows)[list(EXPECTED_COLUMNS)]
    return df.astype({"event_id": "int64", "mission_id": "int64", "c_object_type": "string"}), y


def history_records(df: pd.DataFrame, event_id: int) -> list[dict]:
    part = df[df["event_id"] == event_id].drop(columns=["event_id", "mission_id"])
    return part.astype(object).where(part.notna(), None).to_dict("records")


@pytest.fixture(scope="module")
def world():
    cdms, y = synthetic_history(240, seed=0)
    inputs = cdms[cdms["time_to_tca"] >= CFG.problem.cutoff_days]
    X = build_event_features(inputs, CFG.problem, CFG.features)
    groups = (X.index.to_numpy() % 40)
    pkg = fit_package(X, y[X.index], (y[X.index] >= -6).astype(int), groups, small_ucfg(), MODEL_PARAMS,
                      CFG.problem.high_risk_log10_threshold, version="test-package")
    return {"cdms": cdms, "y": y, "X": X, "pkg": pkg}


def make_client(world, tmp_path, api_key=None) -> TestClient:
    settings = Settings(database_url="sqlite://", model_dir=tmp_path / "models", experiments_dir=tmp_path / "exp",
                        api_key=api_key)
    model = ModelService(settings.model_dir)
    model.use(world["pkg"])
    return TestClient(create_app(settings, model, Database("sqlite://")))


@pytest.fixture
def client(world, tmp_path):
    return make_client(world, tmp_path)


# ------------------------------------------------------------------------------------------------ input handling


def test_cdm_frame_orders_validates_and_matches_training_features(world):
    records = history_records(world["cdms"], 7)[::-1]  # submitted out of order
    df, warnings = cdm_frame(records)
    assert any("re-ordered" in w for w in warnings)
    assert df["time_to_tca"].is_monotonic_decreasing and list(df.columns) == list(EXPECTED_COLUMNS)
    X, n_inputs, more = event_features(df, CFG.problem, CFG.features)
    assert n_inputs == int((df["time_to_tca"] >= 2.0).sum()) and any("ignored" in w for w in more)
    np.testing.assert_allclose(X.iloc[0].to_numpy(float), world["X"].loc[7].to_numpy(float), equal_nan=True)


@pytest.mark.parametrize("records, message", [
    ([{"time_to_tca": 1.0, "risk": -5.0}], "at least 2 days"),
    ([{"time_to_tca": 3.0, "risk": -5.0, "bogus": 1}], "unknown CDM fields: bogus"),
    ([{"time_to_tca": 3.0}], "'risk' is required"),
    ([{"time_to_tca": 3.0, "risk": 0.5}], "must be <= 0"),
    ([{"time_to_tca": 3.0, "risk": "high"}], "must be a number"),
    ([{"time_to_tca": 3.0, "risk": -5.0}, {"time_to_tca": 3.0, "risk": -4.0}], "same time_to_tca"),
    ([{"time_to_tca": 3.0, "risk": -5.0, "c_object_type": "COMET"}], "c_object_type"),
    ([{"time_to_tca": 45.0, "risk": -5.0}], "<= 30"),
])
def test_predict_rejects_unusable_cdms(client, records, message):
    r = client.post("/api/predict", json={"cdms": records})
    assert r.status_code == 422 and message in r.json()["detail"]


# ------------------------------------------------------------------------------------------------ predict


def test_predict_scores_like_the_package_and_explains(client, world):
    r = client.post("/api/predict", json={"cdms": history_records(world["cdms"], 3)})
    assert r.status_code == 200, r.text
    body = r.json()
    p = body["prediction"]
    direct = world["pkg"].predict(world["X"].loc[[3]]).iloc[0]
    assert p["p_high_risk"] == pytest.approx(direct["p_high_risk"])
    assert p["predicted_log10_pc"] == pytest.approx(direct["predicted_log10_pc"])
    assert p["recommendation"] == direct["recommendation"] and p["scoring_mode"] == "live"
    assert p["interval_low"] <= p["predicted_log10_pc"] <= p["interval_high"] <= 0.0
    assert len(body["explanation"]["contributions"]) == 10 and body["event_id"] is None
    assert body["n_input_cdms"] == body["n_cdms"] - 2 and any("ignored" in w for w in body["warnings"])
    assert client.get("/api/events").json()["total"] == 0  # not saved


def test_saved_prediction_becomes_an_event_with_history_and_review(client, world):
    r = client.post("/api/predict", json={"cdms": history_records(world["cdms"], 5), "label": "drill", "save": True})
    assert r.status_code == 200, r.text
    eid = r.json()["event_id"]
    d = client.get(f"/api/events/{eid}").json()
    assert d["event"]["label"] == "drill" and d["event"]["source"] == "user"
    assert d["prediction"]["model_version"] == "test-package" and d["prediction"]["scoring_mode"] == "live"
    assert len(d["explanation"]["contributions"]) == 10
    assert [c["is_input"] for c in d["cdms"]][-2:] == [False, False] and not any(c["is_final"] for c in d["cdms"])
    assert d["orbit"]["available"] is False and "orbital elements" in d["orbit"]["reason"]

    assert client.post(f"/api/events/{eid}/reviews", json={"reviewer": " ana ", "decision": "LAUNCH"}).status_code == 422
    assert client.post("/api/events/999/reviews", json={"reviewer": "ana", "decision": "MONITOR"}).status_code == 404
    r = client.post(f"/api/events/{eid}/reviews", json={"reviewer": " ana ", "decision": "MANOEUVRE", "comment": "ok"})
    assert r.status_code == 201 and r.json()["reviewer"] == "ana" and r.json()["prediction_id"] is not None
    assert client.get("/api/reviews").json()[0]["decision"] == "MANOEUVRE"
    page = client.get("/api/events", params={"reviewed": True, "source": "user"}).json()
    assert page["total"] == 1 and page["items"][0]["last_review_decision"] == "MANOEUVRE"
    assert client.get("/api/events/12345").status_code == 404


def test_api_key_guards_writes_only(world, tmp_path):
    c = make_client(world, tmp_path, api_key="s3cret")
    records = history_records(world["cdms"], 1)
    assert c.post("/api/predict", json={"cdms": records}).status_code == 200
    assert c.post("/api/predict", json={"cdms": records, "save": True}).status_code == 401
    r = c.post("/api/predict", json={"cdms": records, "save": True}, headers={"X-API-Key": "s3cret"})
    assert r.status_code == 200
    eid = r.json()["event_id"]
    review = {"reviewer": "ana", "decision": "MONITOR"}
    assert c.post(f"/api/events/{eid}/reviews", json=review).status_code == 401
    assert c.post(f"/api/events/{eid}/reviews", json=review, headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.post(f"/api/events/{eid}/reviews", json=review, headers={"X-API-Key": "s3cret"}).status_code == 201


def test_health_models_and_missing_model(client, world, tmp_path):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["model_version"] == "test-package" and h["n_events"] == 0
    m = client.get("/api/models").json()
    assert m["loaded"]["version"] == "test-package" and m["available_on_disk"] == []

    settings = Settings(database_url="sqlite://", model_dir=tmp_path / "empty")
    bare = TestClient(create_app(settings, ModelService(settings.model_dir), Database("sqlite://")))
    assert bare.get("/api/health").json()["status"] == "degraded"
    r = bare.post("/api/predict", json={"cdms": history_records(world["cdms"], 1)})
    assert r.status_code == 503 and "unavailable" in r.json()["detail"]
    assert bare.get("/api/models").json()["loaded"] is None


def test_template_lists_every_cdm_field(client):
    t = client.get("/api/predict/template").json()
    names = {c["name"] for c in t["columns"]}
    assert names == set(NUMERIC_FIELDS) | {"c_object_type"} and t["cutoff_days"] == 2.0
    assert {c["name"] for c in t["columns"] if c["required"]} == {"time_to_tca", "risk"}


# ------------------------------------------------------------------------------------------------ ESA load + score


@pytest.fixture
def esa_world(world, tmp_path):
    """Synthetic stand-ins for the model-ready tables and the raw CDM dump (event_key = raw event_id)."""
    cdms, y = world["cdms"], world["y"]
    keys = np.arange(len(y))
    final_ttca = cdms.groupby("event_id")["time_to_tca"].last().to_numpy()
    events = pd.DataFrame({
        "source": np.where(keys % 4 == 0, "test", "train"), "source_event_id": keys, "mission_id": 1 + keys % 3,
        "n_input_cdms": cdms[cdms["time_to_tca"] >= 2].groupby("event_id").size().reindex(keys, fill_value=0),
        "has_input": True, "eligible": keys % 10 != 0, "final_ttca": final_ttca, "final_object_type": "DEBRIS",
        "y_log10_pc": y, "y_high_risk": y >= -6, "y_at_floor": False,
        "latest_input_risk": world["X"]["last_risk"].reindex(keys).to_numpy(),
        "latest_input_ttca": world["X"]["last_time_to_tca"].reindex(keys).to_numpy(),
        "tca_est": pd.Timestamp("2017-01-01"), "tca_span_days": 0.0, "dating_score": 1.0, "date_accepted": True,
        "chaser_group": keys % 40}, index=pd.Index(keys, name="event_key"))
    splits = pd.DataFrame({"s2_r0": keys % 5}, index=events.index)
    mr, proc = tmp_path / "mr", tmp_path / "proc"
    (mr / "esa").mkdir(parents=True)
    (proc / "esa").mkdir(parents=True)
    events.to_parquet(mr / "esa" / "events.parquet")
    splits.to_parquet(mr / "esa" / "splits.parquet")
    world["X"].rename_axis("event_key").to_parquet(mr / "esa" / "features.parquet")
    cdms.to_parquet(proc / "esa" / esa.RAW_FILE)
    cfg = CFG.model_copy(update={"paths": CFG.paths.model_copy(update={"model_ready_dir": mr, "processed_dir": proc})})
    return cfg, events


def test_load_and_score_esa_out_of_fold(world, esa_world, monkeypatch):
    cfg, events = esa_world
    monkeypatch.setattr("ml.explainability.run.load_uncertainty_config", small_ucfg)
    monkeypatch.setattr("ml.baselines.run.load_baselines_config", lambda: {"models": MODEL_PARAMS})
    db = Database("sqlite://")
    db.create_all()
    model = ModelService(cfg.model_ready_dir)
    model.use(world["pkg"])
    with db.transaction() as s:
        out = esa.load_esa(s, cfg, log=lambda m: None)
    assert out == {"events": 240, "cdms": len(world["cdms"]), "skipped": False}
    with db.transaction() as s:
        assert esa.load_esa(s, cfg, log=lambda m: None)["skipped"]
        counts = esa.score_esa(s, cfg, model, mode="oof", log=lambda m: None)
    assert counts == {"out_of_fold": int(events["eligible"].sum()), "deployed_unseen": int((~events["eligible"]).sum())}
    with db.session() as s:
        n_final = s.scalar(select(func.count()).select_from(CDM).where(CDM.is_final.is_(True)))
        n_input = s.scalar(select(func.count()).select_from(CDM).where(CDM.is_input.is_(True)))
        assert n_final == 240 and n_input == int(events["n_input_cdms"].sum())
        assert s.scalar(select(func.count()).select_from(Explanation)) == 240
        ev = s.scalar(select(Event).where(Event.event_key == "esa:10"))
        assert ev.high_risk is None and not ev.eligible  # labels are only kept for eligible events

    # rescoring keeps one current prediction per event
    with db.transaction() as s:
        esa.score_esa(s, cfg, model, mode="deployed", log=lambda m: None)
    with db.session() as s:
        assert s.scalar(select(func.count()).select_from(Prediction)) == 480
        assert s.scalar(select(func.count()).select_from(Prediction).where(Prediction.is_current.is_(True))) == 240


def test_dashboard_queries_after_scoring(world, esa_world, tmp_path):
    cfg, events = esa_world
    db = Database("sqlite://")
    db.create_all()
    model = ModelService(tmp_path)
    model.use(world["pkg"])
    with db.transaction() as s:
        esa.load_esa(s, cfg, limit=50, log=lambda m: None)
        esa.score_esa(s, cfg, model, mode="deployed", log=lambda m: None)
    c = TestClient(create_app(Settings(database_url="sqlite://", model_dir=tmp_path), model, db))
    o = c.get("/api/stats/overview").json()
    assert o["n_events"] == 50 and o["n_scored"] == 50 and sum(o["recommendation_counts"].values()) == 50
    assert o["n_high_risk"] == min(50, int((events["eligible"] & events["y_high_risk"]).sum()))  # high-risk first
    assert o["outcome"] == []  # in-sample scores never enter the held-out outcome table
    assert sum(sum(v) for v in o["predicted_histogram"]["counts"].values()) == 50

    page = c.get("/api/events", params={"limit": 7, "offset": 7, "sort": "predicted"}).json()
    assert page["total"] == 50 and len(page["items"]) == 7
    first = c.get("/api/events", params={"limit": 50, "sort": "predicted"}).json()["items"]
    preds = [i["predicted_log10_pc"] for i in first]
    assert preds == sorted(preds, reverse=True) and [i["id"] for i in first[7:14]] == [i["id"] for i in page["items"]]
    rr = c.get("/api/events", params={"recommendation": "REVIEW REQUIRED", "limit": 200}).json()
    assert rr["total"] == o["recommendation_counts"]["REVIEW REQUIRED"]
    assert c.get("/api/events", params={"q": "%"}).json()["total"] == 0  # wildcards are escaped
    assert c.get("/api/events", params={"q": "esa:1"}).json()["total"] >= 1
    d = c.get(f"/api/events/{first[0]['id']}").json()
    assert d["orbit"]["available"] is False and "anonymised" in d["orbit"]["reason"]
    assert d["cdms"][-1]["is_final"] and d["prediction"]["scoring_mode"] in ("deployed_in_sample", "deployed_unseen")


# ------------------------------------------------------------------------------------------------ reports, orbital


def test_reports_serve_only_existing_tables(client, tmp_path):
    assert client.get("/api/reports/metrics").json() == {"phases": {}}
    (tmp_path / "exp" / "phase5").mkdir(parents=True)
    pd.DataFrame({"split": ["S1"], "pool": ["official"], "coverage": [0.95], "width": [np.nan]}).to_parquet(
        tmp_path / "exp" / "phase5" / "metrics.parquet")
    body = client.get("/api/reports/metrics").json()
    assert body["phases"]["phase5"]["metrics"] == [{"split": "S1", "pool": "official", "coverage": 0.95, "width": None}]


def test_orbital_example_and_validation(client):
    ex = client.get("/api/orbital/example").json()
    assert "SYNTHETIC" in ex["tle_b"]
    r = client.post("/api/orbital/conjunction", json={k: ex[k] for k in ("tle_a", "tle_b", "start_utc", "duration_h")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["approaches"][0]["miss_distance_km"] < 1.0 and not body["approaches"][0]["at_window_edge"]
    assert len(body["tracks"]["objects"]) == 2 and "not an operational" in body["disclaimer"]
    bad = client.post("/api/orbital/conjunction", json={"tle_a": "1 00005U", "tle_b": ex["tle_b"]})
    assert bad.status_code == 422 and "invalid TLE" in bad.json()["detail"]
    same = client.post("/api/orbital/conjunction", json={"tle_a": ex["tle_a"], "tle_b": ex["tle_a"]})
    assert same.status_code == 422 and "identical" in same.json()["detail"]
    assert client.post("/api/orbital/conjunction",
                       json={"tle_a": ex["tle_a"], "tle_b": ex["tle_b"], "duration_h": 500}).status_code == 422


# ------------------------------------------------------------------------------------------------ real data


@pytest.mark.realdata
@pytest.mark.skipif(not (CFG.esa_processed_dir / esa.RAW_FILE).exists() or
                    not (CFG.model_ready_dir / "features.parquet").exists(), reason="ESA data not built")
def test_api_feature_path_reproduces_training_features_on_real_events():
    events = pd.read_parquet(CFG.model_ready_dir / "events.parquet")
    feats = pd.read_parquet(CFG.model_ready_dir / "features.parquet")
    keys = events.index[events["eligible"]].to_numpy()[::200]  # ~53 events from both source files
    raw = esa.raw_cdms(CFG, keys)
    for key in keys:
        part = raw[raw["event_id"] == key].drop(columns=["source_row", "event_id", "mission_id"], errors="ignore")
        df, _ = cdm_frame(part.astype(object).where(part.notna(), None).to_dict("records"))
        X, _, _ = event_features(df, CFG.problem, CFG.features)
        np.testing.assert_allclose(X.iloc[0][feats.columns].to_numpy(float), feats.loc[key].to_numpy(float),
                                   rtol=1e-9, atol=1e-9, equal_nan=True, err_msg=f"event {key}")


# ------------------------------------------------------------------------------------------------ live orbital data
# CelesTrak is mocked: these tests never touch the network.

ISS_GP = ("ISS (ZARYA)             \n"
          "1 25544U 98067A   26340.93944252  .00008972  00000+0  16631-3 0  9998\n"
          "2 25544  51.6298 165.1374 0007394 102.8447 257.3368 15.49758380598533\n")
SOCRATES_CSV = (
    "NORAD_CAT_ID_1,OBJECT_NAME_1,DSE_1,NORAD_CAT_ID_2,OBJECT_NAME_2,DSE_2,TCA,TCA_RANGE,TCA_RELATIVE_SPEED,MAX_PROB,DILUTION\n"
    "1,PAST [+],1,2,B,1,2000-01-01 00:00:00.000,0.01,10.0,5.0E-01,0\n"
    "3,STATION [+],1,4,VISITOR [+],1,2999-01-01 00:00:00.000,0.006,0.000,1.0E-01,0\n"
    "5,SAT A [+],1,6,SAT B [-],1,2999-01-02 00:00:00.000,0.05,7.5,1.0E-02,0\n"
    "6,SAT B,1,5,SAT A,1,2999-01-03 00:00:00.000,0.06,7.5,9.0E-03,0\n"
    "7,SAT C,1,8,SAT D,1,2999-01-04 00:00:00.000,0.10,12.0,1.0E-03,0\n")


SATCAT_CSV = (
    "OBJECT_NAME,OBJECT_ID,NORAD_CAT_ID,OBJECT_TYPE,OPS_STATUS_CODE,OWNER,LAUNCH_DATE,LAUNCH_SITE,DECAY_DATE,PERIOD,"
    "INCLINATION,APOGEE,PERIGEE,RCS,DATA_STATUS_CODE,ORBIT_CENTER,ORBIT_TYPE\n"
    "SAT A,2000-001A,5,PAY,+,US,2000-01-01,AFETR,,95.0,53.0,560,540,,,EA,ORB\n"
    "SAT B,2000-002A,6,PAY,+,US,2000-01-01,AFETR,,1436.1,0.05,35792,35780,,,EA,ORB\n"
    "GONE,1990-001A,7,DEB,D,US,1990-01-01,AFETR,1999-01-01,90.0,51.0,300,280,,,EA,IMP\n"
    "ISS (ZARYA),1998-067A,25544,PAY,+,ISS,1998-11-20,TYMSC,,92.9,51.63,423,417,,,EA,ORB\n"
    "OLD SAT,2001-001A,90004,PAY,-,US,2001-01-01,AFETR,,92.9,60.0,423,417,,,EA,ORB\n"
    "SL-16 R/B,2002-001B,90005,R/B,,CIS,2002-01-01,TYMSC,,92.9,71.0,423,417,,,EA,ORB\n")


def _with_field(line: str, start: int, stop: int, value: str) -> str:
    body = line[:start] + value + line[stop:68]
    return body + str(checksum(body))


def _iss_variant(norad: int, name: str, inc: float | None = None, mean_motion: float | None = None) -> str:
    """The ISS elements under another catalogue number, optionally tilted or moved to another orbit size."""
    l1, l2 = ISS_GP.splitlines()[1:3]
    l1, l2 = _with_field(l1, 2, 7, f"{norad:05d}"), _with_field(l2, 2, 7, f"{norad:05d}")
    if inc is not None:
        l2 = _with_field(l2, 8, 16, f"{inc:8.4f}")
    if mean_motion is not None:
        l2 = _with_field(l2, 52, 63, f"{mean_motion:11.8f}")
    return f"{name}\n{l1}\n{l2}\n"


TILTED_COPY = _iss_variant(90001, "TILTED COPY", inc=51.6298 + 2.0)
# CelesTrak's active group, all at the ISS epoch: a copy in a plane tilted by 2 deg (meets the ISS at every node),
# one tilted by 0.1 deg (flies along with it at ~10 m/s) and one in a GPS-sized orbit (never near it)
ACTIVE_GP = (ISS_GP + TILTED_COPY + _iss_variant(90002, "NEAR TWIN", inc=51.6298 + 0.1)
             + _iss_variant(90003, "HIGH SAT", mean_motion=2.0056) + "1 not a TLE\n")
# Space-Track's full catalogue (3LE: "0 NAME" lines): the ISS, the tilted copy (not in SATCAT), a dead satellite, a
# rocket body and a piece of debris that SATCAT does not list (classified from its name)
SPACETRACK_GP = "".join(
    f"0 {gp.splitlines()[0].strip()}\n" + "\n".join(gp.splitlines()[1:3]) + "\n"
    for gp in (ISS_GP, TILTED_COPY, _iss_variant(90004, "OLD SAT", inc=60.0), _iss_variant(90005, "SL-16 R/B", inc=71.0),
               _iss_variant(90006, "FENGYUN 1C DEB", inc=98.8)))


class _Calls(list):
    fail_active = False  # answer the active-group download with HTTP 403
    bad_login = False  # Space-Track rejects the login


class _FakeSession:  # requests.Session for Space-Track: login, the GP query, logout
    def __init__(self, calls):
        self.calls = calls

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def post(self, url, data=None, timeout=None):
        self.calls.append((url, {"identity": data["identity"]}))
        return _FakeResponse('{"Login":"Failed"}' if self.calls.bad_login else '""')

    def get(self, url, timeout=None):
        self.calls.append((url, None))
        return _FakeResponse('"Successfully logged out"' if url.endswith("/logout") else SPACETRACK_GP)


class _FakeResponse:
    def __init__(self, text, status_code=200):
        self.text, self.status_code, self.encoding = text, status_code, "utf-8"
        self.content = text.encode("utf-8")

    def iter_lines(self, decode_unicode=True):
        yield from self.text.splitlines()

    def close(self):
        pass


@pytest.fixture
def celestrak(monkeypatch):
    from backend.app.services import live_orbits
    calls = _Calls()

    def fake_get(url, params=None, timeout=None, stream=False):
        calls.append((url, params))
        if "SOCRATES" in url:
            return _FakeResponse(SOCRATES_CSV)
        if "satcat" in url:
            return _FakeResponse(SATCAT_CSV)
        if (params or {}).get("GROUP") == "active":
            return _FakeResponse("", 403) if calls.fail_active else _FakeResponse(ACTIVE_GP)
        if params["CATNR"] == "25544":
            return _FakeResponse(ISS_GP)
        if params["CATNR"] == "503":
            return _FakeResponse("", 503)
        if params["CATNR"] == "404":
            return _FakeResponse("No GP data found", 404)
        return _FakeResponse("No GP data found")

    live_orbits.clear_cache()
    monkeypatch.setattr(live_orbits.requests, "get", fake_get)
    monkeypatch.setattr(live_orbits.requests, "Session", lambda: _FakeSession(calls))
    for k in live_orbits.SPACETRACK_ENV:
        monkeypatch.delenv(k, raising=False)
    yield calls
    live_orbits.clear_cache()


def test_live_tle_fetches_caches_and_screens(client, celestrak):
    r = client.get("/api/orbital/live/tle", params={"norad_id": 25544})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["name"] == "ISS (ZARYA)" and body["tle"].splitlines()[1].startswith("1 25544U")
    assert client.get("/api/orbital/live/tle", params={"norad_id": 25544}).status_code == 200
    assert len(celestrak) == 1  # second call served from the cache
    ex = client.get("/api/orbital/example").json()
    screen = client.post("/api/orbital/conjunction", json={"tle_a": body["tle"], "tle_b": ex["tle_a"], "duration_h": 2})
    assert screen.status_code == 200, screen.text
    orbits = [o["orbit"] for o in screen.json()["objects"]]
    assert orbits[0]["regime"] == "LEO" and orbits[1]["regime"] == "MEO"  # ISS; Vanguard 1 (650 x 3,800 km)
    assert client.get("/api/orbital/live/tle", params={"norad_id": 99999}).status_code == 404
    gone = client.get("/api/orbital/live/tle", params={"norad_id": 404})
    assert gone.status_code == 404 and "no public elements" in gone.json()["detail"]
    down = client.get("/api/orbital/live/tle", params={"norad_id": 503})
    assert down.status_code == 502 and "HTTP 503" in down.json()["detail"]
    assert client.get("/api/orbital/live/tle", params={"norad_id": 0}).status_code == 422


def test_live_conjunctions_skip_past_docked_and_duplicate_pairs(client, celestrak):
    body = client.get("/api/orbital/live/conjunctions", params={"limit": 10}).json()
    pairs = [(c["norad_id_1"], c["norad_id_2"]) for c in body["items"]]
    assert pairs == [(5, 6), (7, 8)]
    first, second = body["items"]
    assert first["orbit_1"]["regime"] == "LEO" and first["orbit_2"]["regime"] == "GEO"
    assert second["orbit_1"] is None  # decayed objects are not in the regime catalogue
    assert body["items"][0]["name_1"] == "SAT A" and body["items"][0]["name_2"] == "SAT B"
    assert "not this project's ML model" in body["note"]
    assert len(client.get("/api/orbital/live/conjunctions", params={"limit": 1}).json()["items"]) == 1


def _positions(client, start: datetime, steps: int) -> np.ndarray:
    r = client.get("/api/orbital/live/positions", params={"start_utc": start.isoformat(), "steps": steps})
    assert r.status_code == 200, r.text
    return np.frombuffer(r.content, "<f4").reshape(steps, int(r.headers["x-sw5-count"]), 3)


def test_live_satellites_and_positions_share_one_download(client, celestrak):
    r = client.get("/api/orbital/live/satellites")
    assert r.status_code == 200, r.text
    sats = r.json()
    assert sats["count"] == 4 and sats["norad_ids"] == [25544, 90001, 90002, 90003]
    assert sats["names"][0] == "ISS (ZARYA)" and sats["regimes"] == ["LEO", "LEO", "LEO", "MEO"]

    iss = parse_tle(ISS_GP)
    pos = client.get("/api/orbital/live/positions",
                     params={"start_utc": iss.epoch.isoformat(), "step_s": 60, "steps": 3})
    assert pos.status_code == 200 and pos.headers["content-type"] == "application/octet-stream"
    assert pos.headers["x-sw5-catalog"] == sats["catalog"] and pos.headers["x-sw5-count"] == "4"
    arr = np.frombuffer(pos.content, "<f4").reshape(3, 4, 3)
    times = np.datetime64(iss.epoch.replace(tzinfo=None), "ns") + np.arange(3) * np.timedelta64(60, "s")
    r_teme, v_teme = Propagator(iss).state(times)
    jd_w, jd_f = julian_date_split(times)
    np.testing.assert_allclose(arr[:, 0], teme_to_ecef(r_teme, v_teme, jd_w + jd_f)[0], atol=0.01)
    assert 26000 < np.linalg.norm(arr[0, 3]) < 27000  # the GPS-sized orbit
    assert sum((p or {}).get("GROUP") == "active" for _, p in celestrak) == 1

    far = client.get("/api/orbital/live/positions", params={"start_utc": "2031-01-01T00:00:00Z"})
    assert far.status_code == 422 and "days from" in far.json()["detail"]
    assert client.get("/api/orbital/live/positions", params={"steps": 1}).status_code == 422
    n = len(celestrak)
    tle = client.get("/api/orbital/live/tle", params={"norad_id": 90001}).json()
    assert tle["name"] == "TILTED COPY" and len(celestrak) == n  # served from the catalogue


def test_live_satellite_details_track_and_catalogue_facts(client, celestrak):
    client.get("/api/orbital/live/satellites")
    epoch = parse_tle(ISS_GP).epoch
    r = client.get("/api/orbital/live/satellites/25544", params={"at": epoch.isoformat()})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["name"] == "ISS (ZARYA)" and d["in_catalog"] is True and d["tle"].splitlines()[1].startswith("1 25544U")
    assert (d["intl_designator"], d["owner"], d["launch_date"]) == ("1998-067A", "ISS", "1998-11-20")
    assert (d["object_type"], d["ops_status"]) == ("Payload", "Operational")
    assert d["orbit"]["regime"] == "LEO" and 15.4 < d["revs_per_day"] < 15.6
    assert 400 < d["state"]["alt_km"] < 440 and 7.6 < d["state"]["speed_km_s"] < 7.7
    track = d["track"]
    assert len(track["ecef_km"]) == len(track["alt_km"]) == len(track["sunlit"]) == 181
    assert track["step_s"] * 180 == pytest.approx(d["orbit"]["period_min"] * 60, rel=1e-3)
    assert track["ecef_km"][0] == pytest.approx(_positions(client, epoch, 2)[0, 0].tolist(), abs=0.01)

    other = client.get("/api/orbital/live/satellites/90001", params={"at": epoch.isoformat()}).json()
    assert other["intl_designator"] == "1998-067A" and other["owner"] is None  # not in SATCAT: from the TLE
    assert client.get("/api/orbital/live/satellites/99999").status_code == 404
    assert client.get("/api/orbital/live/satellites/25544",
                      params={"at": "2031-01-01T00:00:00Z"}).status_code == 422


def test_live_screen_finds_node_crossings_and_formation_flyers(client, celestrak):
    start = parse_tle(ISS_GP).epoch - timedelta(minutes=30)
    r = client.get("/api/orbital/live/screen",
                   params={"norad_id": 25544, "hours": 6, "start_utc": start.isoformat()})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["candidates"] == 2 and body["catalogue_size"] == 4  # the GPS-sized orbit never reaches the ISS
    assert {a["name"] for a in body["approaches"]} == {"TILTED COPY"}
    first = body["approaches"][0]
    assert first["miss_distance_km"] < 1.0 and 0.2 < first["relative_speed_km_s"] < 0.35
    assert first["orbit"]["regime"] == "LEO" and 0.0 <= first["pc_assumed_covariance"] <= 1.0
    assert [f["name"] for f in body["flying_together"]] == ["NEAR TWIN"]
    assert "active satellites" in body["note"] and body["disclaimer"]
    assert body["found"] == len(body["approaches"]) and body["complete"]
    assert body["note"].startswith(f"{body['found']} approach")
    pair = client.post("/api/orbital/conjunction", json={
        "tle_a": ISS_GP, "tle_b": TILTED_COPY, "start_utc": start.isoformat(), "duration_h": 6}).json()
    assert pair["approaches"][0]["miss_distance_km"] == pytest.approx(first["miss_distance_km"], abs=1e-3)
    assert client.get("/api/orbital/live/screen", params={"norad_id": 25544, "hours": 100}).status_code == 422


def test_live_conjunctions_of_one_object(client, celestrak):
    body = client.get("/api/orbital/live/conjunctions", params={"norad_id": 6}).json()
    assert [(c["norad_id_1"], c["norad_id_2"]) for c in body["items"]] == [(5, 6)]
    assert client.get("/api/orbital/live/conjunctions", params={"norad_id": 12345}).json()["items"] == []
    assert sum("SOCRATES" in u for u, _ in celestrak) == 1


def test_live_downloads_survive_restarts_and_fall_back_when_refused(client, celestrak, tmp_path, monkeypatch):
    from backend.app.services import live_orbits
    monkeypatch.setenv("SW5_LIVE_CACHE_DIR", str(tmp_path))
    assert client.get("/api/orbital/live/satellites").json()["count"] == 4
    copy_file = tmp_path / "gp-active.tle"
    assert copy_file.exists()
    live_orbits.clear_cache()  # as after an API restart
    n = len(celestrak)
    assert client.get("/api/orbital/live/satellites").json()["count"] == 4 and len(celestrak) == n

    old = time.time() - 3 * 3600  # older than CelesTrak's 2-hour update cycle
    os.utime(copy_file, (old, old))
    live_orbits.clear_cache()
    celestrak.fail_active = True
    stale = client.get("/api/orbital/live/satellites").json()
    assert stale["count"] == 4 and len(celestrak) == n + 1
    assert datetime.fromisoformat(stale["fetched_utc"]).timestamp() == pytest.approx(old, abs=1)

    copy_file.unlink()
    live_orbits.clear_cache()
    refused = client.get("/api/orbital/live/satellites")
    assert refused.status_code == 502 and "HTTP 403" in refused.json()["detail"]
    assert client.get("/api/orbital/live/satellites").status_code == 502 and len(celestrak) == n + 2  # not retried


def test_live_sky_uses_space_track_for_every_tracked_object(client, celestrak, monkeypatch):
    from backend.app.services import live_orbits
    monkeypatch.setenv("SPACETRACK_USERNAME", "user@example.com")
    monkeypatch.setenv("SPACETRACK_PASSWORD", "test-only-password")
    sats = client.get("/api/orbital/live/satellites").json()
    assert sats["full_catalogue"] is True and sats["hint"] is None and sats["count"] == 5
    assert sats["catalog"].startswith("st-") and "Space-Track" in sats["source"]
    assert dict(zip(sats["norad_ids"], sats["kinds"])) == {
        25544: "active", 90001: "unknown", 90004: "inactive", 90005: "rocket", 90006: "debris"}
    start = parse_tle(ISS_GP).epoch
    pos = client.get("/api/orbital/live/positions", params={"start_utc": start.isoformat(), "steps": 2})
    assert pos.headers["x-sw5-catalog"] == sats["catalog"] and pos.headers["x-sw5-count"] == "5"
    deb = client.get("/api/orbital/live/satellites/90006", params={"at": start.isoformat()}).json()
    assert deb["in_catalog"] is True and deb["name"] == "FENGYUN 1C DEB"
    screen = client.get("/api/orbital/live/screen", params={"norad_id": 25544, "hours": 6,
                                                            "start_utc": (start - timedelta(minutes=30)).isoformat()})
    assert screen.status_code == 200 and screen.json()["catalogue_size"] == 5
    assert "tracked objects" in screen.json()["note"] and "Space-Track" in screen.json()["source"]
    client.get("/api/orbital/live/satellites")
    spacetrack = [url for url, _ in celestrak if "space-track.org" in url]
    assert spacetrack == [live_orbits.SPACETRACK_LOGIN_URL, live_orbits.SPACETRACK_GP_URL,
                          live_orbits.SPACETRACK_LOGOUT_URL]  # one login, one download, one logout: then the cache
    assert not any((p or {}).get("GROUP") == "active" for _, p in celestrak)


def test_live_sky_falls_back_to_active_satellites_without_space_track(client, celestrak, monkeypatch):
    sats = client.get("/api/orbital/live/satellites").json()
    assert sats["full_catalogue"] is False and "SPACETRACK_USERNAME" in sats["hint"] and set(sats["kinds"]) == {"active"}
    assert not any("space-track.org" in url for url, _ in celestrak)  # not set up: never contacted
    monkeypatch.setenv("SPACETRACK_USERNAME", "user@example.com")
    monkeypatch.setenv("SPACETRACK_PASSWORD", "pw-that-must-not-leak")
    celestrak.bad_login = True
    for _ in range(3):
        sats = client.get("/api/orbital/live/satellites").json()
        assert sats["full_catalogue"] is False and sats["count"] == 4
        assert "rejected the login" in sats["hint"] and "pw-that-must-not-leak" not in sats["hint"]
    assert sum(url.endswith("/ajaxauth/login") for url, _ in celestrak) == 1  # a failed login waits an hour
