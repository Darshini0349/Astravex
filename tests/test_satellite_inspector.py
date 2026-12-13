"""Satellite Inspector endpoints, on a small offline catalogue (no network)."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from backend.app.db import Database
from backend.app.main import create_app
from backend.app.services import live_orbits as lo
from backend.app.settings import Settings
from orbital_engine.propagation import parse_tle
from orbital_engine.sky import SatelliteSet
from tests.test_orbital_engine import with_field

ISS = ("ISS (ZARYA)\n1 25544U 98067A   26340.93944252  .00008972  00000+0  16631-3 0  9998\n"
       "2 25544  51.6298 165.1374 0007394 102.8447 257.3368 15.49758380598533")


def _variant(norad: int, name: str, inc: float, ma: float):
    l1, l2 = ISS.splitlines()[1:]
    l1 = with_field(l1, 2, 7, f"{norad:05d}")
    l2 = with_field(with_field(with_field(l2, 2, 7, f"{norad:05d}"), 8, 16, f"{inc:8.4f}"), 43, 51, f"{ma:8.4f}")
    return parse_tle(f"{l1}\n{l2}", name=name)


@pytest.fixture
def client(monkeypatch, tmp_path):
    lo.clear_cache()
    tles = [parse_tle(ISS), _variant(90001, "NEIGHBOUR DEB", 51.6298, 257.40), _variant(90002, "CROSSER R/B", 97.5, 10.0)]
    cat = lo.LiveCatalog(datetime.now(timezone.utc), SatelliteSet(tles), "spacetrack")
    by_id = {t.norad_id: t for t in tles}

    def tle_object(i):
        if i not in by_id:
            raise lo.ObjectNotFound(f"no public elements for NORAD {i}")
        return by_id[i], cat.fetched_utc, True
    monkeypatch.setattr(lo, "sky_catalog", lambda: (cat, None))
    monkeypatch.setattr(lo, "tle_object", tle_object)
    monkeypatch.setattr(lo, "object_kinds", lambda c: ["active", "debris", "rocket"])
    monkeypatch.setattr(lo, "satcat", lambda: (_ for _ in ()).throw(lo.LiveDataError("offline")))
    monkeypatch.setattr(lo, "conjunctions_for", lambda i, n=20: ([], cat.fetched_utc))
    monkeypatch.setattr(lo, "conjunction_report", lambda per_bucket=50, hours=48: ([], 0, cat.fetched_utc))
    app = create_app(Settings(database_url="sqlite://", model_dir=tmp_path, api_key="k"), database=Database("sqlite://"))
    return TestClient(app)


def test_search_by_name_and_id(client):
    assert [i["norad_id"] for i in client.get("/api/satellites/search?q=ISS").json()["items"]] == [25544]
    assert client.get("/api/satellites/search?q=9000").json()["items"][0]["norad_id"] == 90001
    assert client.get("/api/satellites/search?q=deb").json()["items"][0]["kind"] == "debris"


def test_details_and_not_found(client):
    d = client.get("/api/satellites/25544").json()
    assert d["name"] == "ISS (ZARYA)" and d["orbit"]["regime"] == "LEO" and d["tle_age_days"] >= 0
    assert isinstance(d["low_confidence"], bool) and "track" in d
    r = client.get("/api/satellites/12345")
    assert r.status_code == 404


def test_risk_timeline_and_nearest(client):
    r = client.get("/api/satellites/25544/risk?hours=48").json()
    assert r["status"] in {"MANOEUVRE", "REVIEW REQUIRED", "NO-MANOEUVRE"}
    assert r["n_close"] == len(r["approaches"]) and all(a["miss_distance_km"] <= 5 for a in r["approaches"])
    if r["n_close"] == 0:
        assert r["status"] == "NO-MANOEUVRE" and r["worst"] is None
    t = client.get("/api/satellites/25544/timeline?hours=48&extra=90002").json()
    assert t["steps"] == len(t["primary_ecef_km"]) and t["danger_km"] > 0
    assert any(s["norad_id"] == 90002 and len(s["distance_km"]) == t["steps"] for s in t["series"])
    n = client.get("/api/satellites/25544/nearest?n=2").json()["objects"]
    assert [o["norad_id"] for o in n][0] == 90001 and n[0]["distance_km"] < n[1]["distance_km"]


def test_seven_days_and_at_risk(client):
    assert client.get("/api/satellites/25544/risk?hours=168").json()["source"].startswith("CelesTrak SOCRATES")
    assert client.get("/api/satellites/at-risk").json()["items"] == []


def test_watchlist_needs_key_and_round_trips(client):
    assert client.post("/api/watchlist/25544").status_code in (401, 403)
    assert client.post("/api/watchlist/25544", headers={"X-API-Key": "k"}).status_code == 200
    items = client.get("/api/watchlist").json()["items"]
    assert [i["norad_id"] for i in items] == [25544] and items[0]["status"] in {"MANOEUVRE", "REVIEW REQUIRED", "NO-MANOEUVRE"}
    assert client.post("/api/watchlist/12345", headers={"X-API-Key": "k"}).status_code == 404
    assert client.delete("/api/watchlist/25544").status_code in (401, 403)
    assert client.delete("/api/watchlist/25544", headers={"X-API-Key": "k"}).status_code == 200
    assert client.get("/api/watchlist").json()["items"] == []
