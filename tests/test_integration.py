"""Integration: the pieces wired together as they are deployed.

* the CLI bootstrap fills a database file, then an app built only from ``SW5_*`` environment variables serves it,
  with the model package loaded from disk;
* the same flow on PostgreSQL when ``SW5_TEST_DATABASE_URL`` names a disposable database (CI provides one);
* the dashboard's API client only calls routes the API has;
* docker-compose, nginx and the Dockerfiles agree with each other and with the repository;
* the API image pins the library versions the model package is pickled with.

SYNTHETIC DATA NOTICE: as in ``test_api.py``, the CDM histories are random toy data that only exercise software logic.
"""
from __future__ import annotations

import importlib.metadata as md
import os
import re

import pandas as pd
import pytest
import yaml

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")
pytest.importorskip("sgp4")

from fastapi.testclient import TestClient  # noqa: E402

from backend.app import cli  # noqa: E402
from backend.app.db import Database  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from backend.app.services import esa  # noqa: E402
from backend.app.services.model_service import ModelService  # noqa: E402
from backend.app.settings import Settings, get_settings  # noqa: E402
from ml.config import REPO_ROOT  # noqa: E402
from tests.test_api import MODEL_PARAMS, esa_world, history_records, small_ucfg, world  # noqa: E402,F401  (fixtures)

KEY = "integration-key"
QUIET = lambda m: None  # noqa: E731


def _user_flow(c: TestClient, world) -> int:
    """Score and save one submitted event, review it, and return its id."""
    records = history_records(world["cdms"], 5)
    assert c.post("/api/predict", json={"cdms": records, "save": True}).status_code == 401
    r = c.post("/api/predict", json={"cdms": records, "save": True, "label": "integration"}, headers={"X-API-Key": KEY})
    assert r.status_code == 200, r.text
    eid = r.json()["event_id"]
    review = {"reviewer": "it", "decision": "MONITOR", "comment": "await the next CDM"}
    assert c.post(f"/api/events/{eid}/reviews", json=review, headers={"X-API-Key": KEY}).status_code == 201
    d = c.get(f"/api/events/{eid}").json()
    assert d["event"]["label"] == "integration" and d["prediction"]["scoring_mode"] == "live"
    assert len(d["explanation"]["contributions"]) == 10 and d["reviews"][0]["decision"] == "MONITOR"
    return eid


# ------------------------------------------------------------------------------------------------ CLI -> API


def test_bootstrap_cli_then_api_built_from_the_environment(world, esa_world, tmp_path, monkeypatch):
    cfg, events = esa_world
    models = tmp_path / "models"
    world["pkg"].save(models)  # package.joblib + the LATEST pointer, as ml.serving.train_final writes them
    (tmp_path / "exp" / "phase5").mkdir(parents=True)
    pd.DataFrame({"split": ["S1"], "pool": ["official"], "coverage": [0.95]}).to_parquet(
        tmp_path / "exp" / "phase5" / "metrics.parquet")
    url = f"sqlite:///{(tmp_path / 'app.sqlite').as_posix()}"
    for k, v in {"SW5_DATABASE_URL": url, "SW5_MODEL_DIR": str(models), "SW5_EXPERIMENTS_DIR": str(tmp_path / "exp"),
                 "SW5_API_KEY": KEY}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.setattr("backend.app.main.load_config", lambda: cfg)
    monkeypatch.setattr("ml.explainability.run.load_uncertainty_config", small_ucfg)
    monkeypatch.setattr("ml.baselines.run.load_baselines_config", lambda: {"models": MODEL_PARAMS})
    get_settings.cache_clear()
    try:
        assert cli.main(["bootstrap", "--mode", "oof"]) == 0
        assert cli.main(["bootstrap"]) == 0  # a second run loads and scores nothing
        n_eligible = int(events["eligible"].sum())
        assert cli.counts(Database(url)) == {"events": 240, "cdms": len(world["cdms"]), "model_versions": 2,
                                             "predictions": 240, "explanations": 240, "reviews": 0}

        c = TestClient(create_app())  # settings, database and model package all from the environment
        h = c.get("/api/health").json()
        assert (h["status"], h["model_version"], h["n_events"]) == ("ok", "test-package", 240)
        o = c.get("/api/stats/overview").json()
        assert o["scoring_modes"] == {"out_of_fold": n_eligible, "deployed_unseen": 240 - n_eligible}
        assert sum(x["count"] for x in o["outcome"]) == n_eligible  # held-out table: out-of-fold scores only
        assert sum(o["recommendation_counts"].values()) == 240
        m = c.get("/api/models").json()
        assert m["available_on_disk"] == ["test-package"] and m["loaded"]["version"] == "test-package"
        assert {v["version"] for v in m["registered"]} == {"test-package", "oof-s2r0-test-package"}
        assert c.get("/api/reports/metrics").json()["phases"]["phase5"]["metrics"][0]["coverage"] == 0.95
        ex = c.get("/api/predict/example").json()
        assert ex["cdms"] and ex["event_key"].startswith("esa:")

        queue = o["review_queue"]
        eid = _user_flow(c, world)
        o2 = c.get("/api/stats/overview").json()
        assert o2["n_events"] == 241 and o2["n_reviews"] == 1 and o2["review_queue"] == queue  # reviewed: not queued
    finally:
        get_settings.cache_clear()

    # a restarted app sees what the first one stored
    get_settings.cache_clear()
    try:
        again = TestClient(create_app())
        page = again.get("/api/events", params={"source": "user", "reviewed": True}).json()
        assert page["total"] == 1 and page["items"][0]["id"] == eid
    finally:
        get_settings.cache_clear()


# ------------------------------------------------------------------------------------------------ PostgreSQL


def test_postgresql_end_to_end(world, esa_world, tmp_path):
    url = os.environ.get("SW5_TEST_DATABASE_URL")
    if not url:
        pytest.skip("set SW5_TEST_DATABASE_URL to a disposable PostgreSQL database to run this test")
    cfg, events = esa_world
    db = Database(url)
    assert db.backend == "postgresql"
    db.drop_all()
    db.create_all()
    try:
        model = ModelService(tmp_path)
        model.use(world["pkg"])
        with db.transaction() as s:
            esa.load_esa(s, cfg, log=QUIET)
            esa.score_esa(s, cfg, model, mode="deployed", log=QUIET)
        with db.transaction() as s:  # rescoring flips is_current on the earlier rows
            esa.score_esa(s, cfg, model, mode="deployed", log=QUIET)
        c = TestClient(create_app(Settings(database_url=url, model_dir=tmp_path, api_key=KEY), model, db))
        o = c.get("/api/stats/overview").json()
        assert o["n_events"] == 240 and o["n_scored"] == 240
        assert c.get("/api/events", params={"q": "%"}).json()["total"] == 0  # LIKE wildcards are escaped
        page = c.get("/api/events", params={"sort": "p_high_risk", "limit": 5}).json()
        p = [i["p_high_risk"] for i in page["items"]]
        assert page["total"] == 240 and p == sorted(p, reverse=True)
        detail = c.get(f"/api/events/{page['items'][0]['id']}").json()
        assert len(detail["explanation"]["contributions"]) == 10 and isinstance(detail["prediction"]["ood_reasons"], list)
        _user_flow(c, world)
    finally:
        db.drop_all()


# ------------------------------------------------------------------------------------------------ contracts


def _norm(path: str) -> str:
    return re.sub(r"\{[^}]*\}", "{}", path)


def test_dashboard_client_calls_only_existing_routes(tmp_path):
    src = (REPO_ROOT / "frontend" / "src" / "api.ts").read_text(encoding="utf-8")
    calls = re.findall(r'request<.+?>\(\s*([`"])(.+?)\1(?:\s*,\s*\{\s*method:\s*"(\w+)")?', src)
    assert len(calls) >= 12, "the request() pattern no longer matches frontend/src/api.ts"
    app = create_app(Settings(database_url="sqlite://", model_dir=tmp_path), ModelService(tmp_path), Database("sqlite://"))
    routes = {(_norm(p), m.upper()) for p, ops in app.openapi()["paths"].items() for m in ops}
    assert all(p.startswith("/api/") for p, _ in routes)  # nginx and the Vite dev server proxy exactly /api
    for _, path, method in calls:
        path = re.sub(r"\$\{qs\(.*?\)\}", "", path)
        path = _norm(re.sub(r"\$\{[^}]*\}", "{}", path))
        assert ("/api" + path, method or "GET") in routes, f"dashboard calls {method or 'GET'} /api{path}"


def test_deployment_files_agree():
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    svc = compose["services"]
    assert set(svc) == {"db", "api", "web"}
    assert svc["api"]["depends_on"]["db"]["condition"] == "service_healthy"
    assert svc["web"]["depends_on"]["api"]["condition"] == "service_healthy"
    assert "@db:5432/" in svc["api"]["environment"]["SW5_DATABASE_URL"]
    assert "LOKY_MAX_CPU_COUNT" in svc["api"]["environment"]  # caps model-training threads, see .env.example
    assert {"./data:/app/data:ro", "./ml/saved_models:/app/ml/saved_models:ro"} <= set(svc["api"]["volumes"])
    nginx = (REPO_ROOT / "docker" / "nginx.conf").read_text(encoding="utf-8")
    assert re.search(r"location /api/ \{\s*proxy_pass http://api:8000;", nginx)
    for name in ("backend.Dockerfile", "frontend.Dockerfile"):
        text = (REPO_ROOT / "docker" / name).read_text(encoding="utf-8")
        for src in re.findall(r"^COPY (?!--from)(\S+)", text, flags=re.M):
            assert (REPO_ROOT / src).exists(), f"{name} copies {src}, which does not exist"
    ignored = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    assert {"data", "ml/saved_models/*", ".env"} <= set(ignored)  # data, model packages and secrets stay out


@pytest.mark.parametrize("name", ["numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "joblib"])
def test_api_image_pins_the_installed_model_libraries(name):
    pins = {}
    for line in (REPO_ROOT / "docker" / "requirements-api.txt").read_text(encoding="utf-8").splitlines():
        spec = line.split("#")[0].strip()
        if "==" in spec:
            pkg, version = spec.split("==")
            pins[re.sub(r"\[.*\]", "", pkg).strip().lower()] = version.strip()
    try:
        installed = md.version(name)
    except md.PackageNotFoundError:
        pytest.skip(f"{name} is not installed")
    assert pins.get(name) == installed, (
        f"docker/requirements-api.txt pins {name}=={pins.get(name)} but {installed} is installed here: a model "
        "package pickled in this environment must be loaded by the same version in the API image")
