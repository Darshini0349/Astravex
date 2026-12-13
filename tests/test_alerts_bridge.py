"""Alert service (de-duplication, Telegram skipped without credentials, API) and the bridge model (features, scoring,
reasons). Synthetic data only: an in-memory SQLite database and stubbed live data; Telegram is never contacted."""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.app.db import Database
from backend.app.main import create_app
from backend.app.models import Alert
from backend.app.services import alerts, bridge
from backend.app.settings import Settings
from ml.bridge import features


@pytest.fixture
def db():
    d = Database("sqlite://")
    d.create_all()
    return d


@pytest.fixture(autouse=True)
def no_telegram(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)


def _rec(s, id1=1, id2=2, minutes=0, **kw):
    tca = datetime(2030, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=minutes)
    return alerts.record(s, id1=id1, name1="A", id2=id2, name2="B", tca=tca, miss_km=0.2, speed=10.0, pc=3e-4, ai=None, **kw)


def test_same_pair_and_tca_is_stored_once(db):
    with db.session() as s:
        assert _rec(s) is not None
        assert _rec(s) is None                     # exact duplicate
        assert _rec(s, id1=2, id2=1) is None       # same pair, other order
        assert _rec(s, minutes=5) is None          # same pass, TCA re-estimated a few minutes later
        assert _rec(s, minutes=180) is not None    # a later pass of the same pair is a new alert
        assert _rec(s, id2=3) is not None          # another pair
        s.commit()
        assert s.query(Alert).count() == 3


def test_telegram_skipped_quietly_without_credentials(db, monkeypatch):
    called = []
    monkeypatch.setattr(alerts.requests, "post", lambda *a, **k: called.append(1))
    assert not alerts.telegram_configured()
    assert alerts.send_telegram("hi") is False
    with db.session() as s:
        a = alerts.send_test(s)
        assert a.is_test and not a.telegram_sent
    assert called == []


def test_telegram_used_when_configured(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "x")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "y")
    sent = {}
    monkeypatch.setattr(alerts.requests, "post", lambda url, json, timeout: sent.update(json) or SimpleNamespace(status_code=200))
    assert alerts.send_telegram("hello") is True
    assert sent["chat_id"] == "y" and sent["text"] == "hello"


def test_message_has_everything():
    a = Alert(norad_id_1=1, name_1="SAT-A", norad_id_2=2, name_2="DEB-B", tca_utc=datetime.now(timezone.utc) + timedelta(hours=10),
              miss_distance_km=0.25, relative_speed_km_s=11.2, pc=2e-4, ai_risk=0.4, recommendation="MANOEUVRE", is_test=False)
    m = alerts.message(a)
    for part in ("SAT-A", "DEB-B", "UTC", "in ", "250 m", "1 in 5,000", "MANOEUVRE", "AI risk", "/orbit?sat=1"):
        assert part in m


def test_check_turns_manoeuvre_rows_into_alerts(db, monkeypatch):
    from backend.app.services import live_orbits

    tca = datetime.now(timezone.utc) + timedelta(hours=20)
    row = SimpleNamespace(norad_id_1=5, name_1="X", norad_id_2=6, name_2="Y", tca_utc=tca, min_range_km=0.1, relative_speed_km_s=9.0)
    monkeypatch.setattr(live_orbits, "conjunction_report",
                        lambda per_bucket, hours: ([("MANOEUVRE", 1, [row], [5e-4]), ("REVIEW REQUIRED", 1, [row], [1e-5])], None, None))
    monkeypatch.setattr(bridge, "score_conjunction", lambda r, pc: (0.5, ["very close pass"]))
    with db.session() as s:
        assert alerts.check(s) == {"new": 1, "telegram_sent": 0, "telegram": False}
        assert alerts.check(s)["new"] == 0  # second run: no duplicate


def test_alerts_api(tmp_path):
    app = create_app(Settings(database_url="sqlite://", model_dir=tmp_path), database=Database("sqlite://"))
    c = TestClient(app)
    assert c.get("/api/alerts").json()["unread"] == 0
    r = c.post("/api/alerts/test")
    assert r.status_code == 200 and r.json()["is_test"] and r.json()["link"] == "/orbit?sat=25544"
    body = c.get("/api/alerts").json()
    assert body["unread"] == 1 and body["telegram"] is False
    c.post("/api/alerts/read")
    assert c.get("/api/alerts").json()["unread"] == 0


def test_feature_row_matches_feature_list():
    x = features.row(250.0, 10.0, -5.0, 3.0, 800, 780, 820, 760, 98.0, 74.0, 0.001, 0.02, 1.5)
    assert len(x) == len(features.FEATURES)
    assert x[0] == pytest.approx(math.log10(251.0))
    assert x[4] == 790 and x[5] == 790
    x = features.row(250.0, 10.0, -50.0, 3.0, None, None, None, None, None, None, None, None, None)
    assert x[2] == features.RISK_FLOOR and math.isnan(x[4]) and math.isnan(x[10])


@pytest.mark.skipif(bridge.model_version() is None, reason="bridge model package not installed")
def test_bridge_scores_are_probabilities_with_reasons():
    near = bridge.score(features.row(30.0, 14.0, -3.0, 3.0, 800, 780, 800, 780, 98, 82, 0.001, 0.001, 2.0))
    far = bridge.score(features.row(4500.0, 2.0, -30.0, 3.0, 800, 780, 800, 780, 98, 98, 0.001, 0.001, 0.2))
    assert 0 <= far[0] <= near[0] <= 1
    assert near[1] and all(isinstance(r, str) for r in near[1])
    at2 = bridge.score(features.row(30.0, 14.0, -3.0, 2.0, 800, 780, 800, 780, 98, 82, 0.001, 0.001, 2.0))
    soon = bridge.score(features.row(30.0, 14.0, -3.0, 0.5, 800, 780, 800, 780, 98, 82, 0.001, 0.001, 2.0))
    assert soon[0] == at2[0] and "2 days" in soon[1][-1]  # clipped to the training window, and says so
