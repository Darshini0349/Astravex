"""Satellite Inspector: one object's collision risk against every tracked object, its nearest neighbours now, and
distances over time. Screening reuses the engine's altitude-band filter + coarse time grid (orbital_engine.sky) and is
cached per object until the catalogue is next refreshed, so a page opens fast after its first screen."""
from __future__ import annotations

import math
import time
from datetime import datetime, timedelta, timezone

import numpy as np
from scipy.spatial import cKDTree

from backend.app.services import bridge
from backend.app.services import live_orbits as lo
from orbital_engine.coordinate_frames.frames import teme_to_ecef
from orbital_engine.propagation.sgp4_propagator import Propagator, julian_date_split
from orbital_engine.sky import screen_against

SCREEN_HOURS = 48.0
SCREEN_REPORT_KM = 10.0  # only approaches within 5 km are listed; 10 km keeps the refinement cheap
CLOSE_KM = 5.0
NEAREST_TTL_S = 10
LEVELS = lo.REPORT_LEVELS  # MANOEUVRE ≥ 1e-4, REVIEW REQUIRED ≥ 1e-6, else NO-MANOEUVRE
ORDER = {"MANOEUVRE": 2, "REVIEW REQUIRED": 1, "NO-MANOEUVRE": 0}


def level(pc: float | None) -> str:
    for name, lower in LEVELS:
        if (pc or 0.0) >= lower and lower > 0:
            return name
    return "NO-MANOEUVRE"


def _kind_of(cat: lo.LiveCatalog, norad_id: int) -> str | None:
    i = cat.sats.index.get(int(norad_id))
    return lo.object_kinds(cat)[i] if i is not None else None


def search(q: str = "", owner: str | None = None, limit: int = 20) -> list[dict]:
    cat, _ = lo.sky_catalog()
    kinds = lo.object_kinds(cat)
    q = q.strip().upper()
    try:
        sc = lo.satcat()
    except lo.LiveDataError:
        sc = {}
    starts, contains = [], []
    for i, t in enumerate(cat.sats.tles):
        e = sc.get(t.norad_id)
        if owner and (not e or e.owner.upper() not in {o.strip().upper() for o in owner.split(",")}):
            continue
        name = t.label.upper()
        hit = (not q) or str(t.norad_id).startswith(q) or name.startswith(q)
        (starts if hit else contains if q and q in name else []).append(i)
        if len(starts) >= limit:
            break
    out = []
    for i in (starts + contains)[:limit]:
        t = cat.sats.tles[i]
        e = sc.get(t.norad_id)
        out.append({"norad_id": t.norad_id, "name": t.label, "kind": kinds[i], "regime": cat.sats.orbits[i]["regime"],
                    "owner": e.owner if e else None})
    return out


def screening(norad_id: int) -> dict:
    """This project's SGP4 screen of one object against every tracked object for the next 48 h, cached per catalogue."""
    cat, _ = lo.sky_catalog()
    tle, _, _ = lo.tle_object(norad_id)

    def load():
        start = datetime.now(timezone.utc).replace(second=0, microsecond=0)
        t0 = time.perf_counter()
        out = screen_against(cat.sats, tle, start, hours=SCREEN_HOURS, report_km=SCREEN_REPORT_KM, max_results=300)
        out.update(source=cat.source, computed_utc=datetime.now(timezone.utc), compute_s=round(time.perf_counter() - t0, 2))
        return out
    return lo._cached(f"inspect:{norad_id}:{cat.version}", lo.SPACETRACK_TTL_S, load)


def cached_screening(norad_id: int) -> dict | None:
    try:
        cat, _ = lo.sky_catalog()
    except lo.LiveDataError:
        return None
    return lo._peek(f"inspect:{norad_id}:{cat.version}")


def _approach_row(a: dict, primary: dict, cat) -> dict:
    pc = a.get("pc_assumed_covariance")
    if pc is None:
        pc = float(lo.estimated_pc(a["miss_distance_km"]))
    ai = bridge.score_approach({**a, "pc_assumed_covariance": pc}, primary)
    return {"norad_id": a["norad_id"], "name": a["name"], "kind": _kind_of(cat, a["norad_id"]), "tca_utc": a["tca_utc"],
            "miss_distance_km": a["miss_distance_km"], "relative_speed_km_s": a["relative_speed_km_s"],
            "miss_rtn_km": a.get("miss_rtn_km"), "pc": pc, "ai_risk": ai[0] if ai else None,
            "ai_reasons": ai[1] if ai else [], "recommendation": level(pc)}


def risk(norad_id: int, hours: float = 48.0) -> dict:
    cat, _ = lo.sky_catalog()
    now = datetime.now(timezone.utc)
    end = now + timedelta(hours=hours)
    if hours <= SCREEN_HOURS:
        t0 = time.perf_counter()
        sc = screening(norad_id)
        primary = sc["primary"]
        rows = [_approach_row(a, primary, cat) for a in sc["approaches"] if now < a["tca_utc"] <= end]
        source = ("this project's SGP4 screen against every tracked object" if sc.get("source") == "spacetrack"
                  else "this project's SGP4 screen against CelesTrak's active satellites")
        computed, compute_s = sc.get("computed_utc"), sc.get("compute_s")
        served_s = round(time.perf_counter() - t0, 2)
    else:  # 7 days: CelesTrak SOCRATES, which screens every object a week ahead
        conj, fetched = lo.conjunctions_for(norad_id, 200)
        primary = {"orbit": lo.catalogue_orbits({norad_id}).get(norad_id)}
        rows = []
        for c in conj:
            if not now < c.tca_utc <= end:
                continue
            other_first = c.norad_id_1 != norad_id
            oid, oname = (c.norad_id_1, c.name_1) if other_first else (c.norad_id_2, c.name_2)
            a = {"norad_id": oid, "name": oname, "tca_utc": c.tca_utc, "miss_distance_km": c.min_range_km,
                 "relative_speed_km_s": c.relative_speed_km_s, "orbit": lo.catalogue_orbits({oid}).get(oid),
                 "pc_assumed_covariance": float(lo.estimated_pc(c.min_range_km)), "miss_rtn_km": None}
            rows.append(_approach_row(a, primary, cat))
        source, computed, compute_s, served_s = "CelesTrak SOCRATES (7 days)", fetched, None, None
    close = sorted((r for r in rows if r["miss_distance_km"] <= CLOSE_KM), key=lambda r: -r["pc"])
    worst = close[0] if close else None
    status = max((r["recommendation"] for r in close), key=ORDER.get, default="NO-MANOEUVRE")
    return {"norad_id": norad_id, "hours": hours, "status": status, "max_pc": worst["pc"] if worst else 0.0,
            "n_close": len(close), "closest_km": min((r["miss_distance_km"] for r in close), default=None),
            "worst": worst, "approaches": close, "source": source, "computed_utc": computed,
            "compute_s": compute_s, "served_s": served_s, "close_km": CLOSE_KM}


def _nearest_index():
    cat, _ = lo.sky_catalog()
    bucket = int(time.time() // NEAREST_TTL_S)

    def load():
        t = np.datetime64(datetime.now(timezone.utc).replace(tzinfo=None), "ns")
        p = cat.sats.positions_ecef(np.array([t, t + np.timedelta64(1, "s")]))
        r0, v = p[0], p[1] - p[0]
        ok = np.isfinite(r0).all(axis=1)
        idx = np.flatnonzero(ok)
        return {"cat": cat, "r": r0, "v": v, "idx": idx, "tree": cKDTree(r0[idx]), "time": datetime.now(timezone.utc)}
    return lo._cached(f"nearest:{cat.version}:{bucket}", NEAREST_TTL_S * 2, load)


def nearest(norad_id: int, n: int = 10) -> dict:
    ni = _nearest_index()
    cat = ni["cat"]
    i = cat.sats.index.get(int(norad_id))
    if i is None or not np.isfinite(ni["r"][i]).all():
        raise lo.ObjectNotFound(f"NORAD {norad_id} is not in the live catalogue")
    d, j = ni["tree"].query(ni["r"][i], k=n + 1)
    kinds = lo.object_kinds(cat)
    out = []
    for dist, jj in zip(np.atleast_1d(d), np.atleast_1d(j)):
        k = int(ni["idx"][jj])
        if k == i:
            continue
        out.append({"norad_id": int(cat.sats.norad_ids[k]), "name": cat.sats.tles[k].label, "kind": kinds[k],
                    "distance_km": float(dist), "ecef_km": [round(float(x), 2) for x in ni["r"][k]], "relative_speed_km_s": float(np.linalg.norm(ni["v"][k] - ni["v"][i]))})
    return {"norad_id": norad_id, "time_utc": ni["time"], "ecef_km": [round(float(x), 2) for x in ni["r"][i]], "objects": out[:n]}


def timeline(norad_id: int, hours: float = 48.0, top: int = 5, step_min: float = 5.0, extra: int | None = None) -> dict:
    r = risk(norad_id, min(hours, SCREEN_HOURS))
    picks = r["approaches"][:top]
    if extra and all(p["norad_id"] != extra for p in picks):
        hit = next((a for a in r["approaches"] if a["norad_id"] == extra), None)
        if hit is None:
            hit = next(({"norad_id": a["norad_id"], "name": a["name"], "tca_utc": a["tca_utc"], "miss_distance_km": a["miss_distance_km"],
                         "recommendation": level(a.get("pc_assumed_covariance"))} for a in screening(norad_id)["approaches"] if a["norad_id"] == extra), None)
        if hit is None:
            t, _, _ = lo.tle_object(extra)
            hit = {"norad_id": extra, "name": t.label, "tca_utc": None, "miss_distance_km": None, "recommendation": "NO-MANOEUVRE"}
        picks = [*picks, hit]
    if len(picks) < top:  # fill with the next closest approaches beyond 5 km
        sc = screening(norad_id)
        seen = {p["norad_id"] for p in picks}
        for a in sc["approaches"]:
            if len(picks) >= top:
                break
            if a["norad_id"] not in seen and a["tca_utc"] > datetime.now(timezone.utc):
                picks.append({"norad_id": a["norad_id"], "name": a["name"], "tca_utc": a["tca_utc"], "miss_distance_km": a["miss_distance_km"],
                              "recommendation": level(a.get("pc_assumed_covariance"))})
                seen.add(a["norad_id"])
    start = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    steps = int(hours * 60 / step_min) + 1
    times = np.datetime64(start.replace(tzinfo=None), "ns") + (np.arange(steps) * step_min * 60e9).astype("timedelta64[ns]")
    tle, _, _ = lo.tle_object(norad_id)
    jd_w, jd_f = julian_date_split(times)
    rp, vp = Propagator(tle).state(times)
    ecef = lambda r, v: np.round(teme_to_ecef(r, v, jd_w + jd_f)[0], 1)  # noqa: E731
    series = []
    for p in picks:
        try:
            ro, vo = Propagator(lo.tle_object(p["norad_id"])[0]).state(times)
        except Exception:  # noqa: BLE001 - an object SGP4 cannot propagate is skipped
            continue
        d = np.linalg.norm(ro - rp, axis=1)
        series.append({"norad_id": p["norad_id"], "name": p["name"], "tca_utc": p["tca_utc"], "miss_distance_km": p["miss_distance_km"],
                       "recommendation": p["recommendation"], "distance_km": [round(float(x), 3) if math.isfinite(x) else None for x in d],
                       "ecef_km": np.nan_to_num(ecef(ro, vo)).tolist()})
    # the miss distance where Pc reaches the Manoeuvre level with the assumed covariance
    danger = math.sqrt(-2 * lo.REPORT_SIGMA2_KM2 * math.log(1e-4 * 2 * lo.REPORT_SIGMA2_KM2 / lo.REPORT_HBR_KM ** 2))
    return {"norad_id": norad_id, "start_utc": start, "step_min": step_min, "steps": steps, "danger_km": danger, "series": series,
            "primary_ecef_km": np.nan_to_num(ecef(rp, vp)).tolist()}


def at_risk(hours: float = 48.0, limit: int = 10) -> list[dict]:
    buckets, _, _ = lo.conjunction_report(per_bucket=max(50, limit * 4), hours=hours)
    seen: dict[int, dict] = {}
    for name, _count, rows, pcs in buckets:
        for c, pc in zip(rows, pcs):
            for oid, oname, other in ((c.norad_id_1, c.name_1, c.name_2), (c.norad_id_2, c.name_2, c.name_1)):
                if oid not in seen:
                    seen[oid] = {"norad_id": oid, "name": oname, "pc": float(pc), "recommendation": name,
                                 "tca_utc": c.tca_utc, "miss_distance_km": c.min_range_km, "other": other}
            if len(seen) >= limit:
                return list(seen.values())[:limit]
    return list(seen.values())[:limit]


def status_for(norad_id: int, hours: float = 48.0) -> dict:
    """Watch-list status: from this object's cached screen when there is one, else from SOCRATES (fast)."""
    now = datetime.now(timezone.utc)
    sc = cached_screening(norad_id)
    if sc is not None:
        rows = [(a.get("pc_assumed_covariance") or float(lo.estimated_pc(a["miss_distance_km"])), a["tca_utc"])
                for a in sc["approaches"] if now < a["tca_utc"] <= now + timedelta(hours=hours) and a["miss_distance_km"] <= CLOSE_KM]
        src = "screen"
    else:
        try:
            conj, _ = lo.conjunctions_for(norad_id, 200)
        except lo.LiveDataError:
            conj = []
        rows = [(float(lo.estimated_pc(c.min_range_km)), c.tca_utc) for c in conj if now < c.tca_utc <= now + timedelta(hours=hours)]
        src = "socrates"
    status = max((level(pc) for pc, _ in rows), key=ORDER.get, default="NO-MANOEUVRE")
    nxt = min((t for _, t in rows), default=None)
    return {"status": status, "max_pc": max((pc for pc, _ in rows), default=0.0), "next_tca_utc": nxt, "source": src}


QUICK_PICKS = (25544, 48274, 20580)  # ISS, Tiangong, Hubble


def warm(ids_fn, interval_s: float = 1800.0):
    """Background thread: screen the quick picks and the watch list so their pages open from the cache."""
    import logging
    import threading

    log = logging.getLogger(__name__)

    def run():
        while True:
            for nid in dict.fromkeys([*QUICK_PICKS, *ids_fn()]):
                try:
                    screening(nid)
                except Exception as e:  # noqa: BLE001 - the warmer must keep going
                    log.info("inspector warm-up skipped %s: %s", nid, type(e).__name__)
            time.sleep(interval_s)
    t = threading.Thread(target=run, name="inspector-warm", daemon=True)
    t.start()
    return t


def pair_track(id_a: int, id_b: int, tca: datetime, before_s: float = 600.0, after_s: float = 120.0, step_s: float = 1.0) -> dict:
    """Earth-fixed positions of two objects every ``step_s`` around a predicted closest approach (SGP4), one full orbit
    of each for drawing, and this engine's own refined closest approach in the window."""
    from orbital_engine.conjunction.screening import find_approaches

    tca = tca if tca.tzinfo else tca.replace(tzinfo=timezone.utc)
    start = tca - timedelta(seconds=before_s)
    t0 = np.datetime64(start.astimezone(timezone.utc).replace(tzinfo=None), "ns")
    n = int(round((before_s + after_s) / step_s)) + 1
    times = t0 + (np.arange(n) * step_s * 1e9).astype("timedelta64[ns]")
    jd_w, jd_f = julian_date_split(times)
    cat, _ = lo.sky_catalog()
    out = {"start_utc": start, "step_s": step_s, "tca_utc": tca, "objects": []}
    props = []
    for nid in (id_a, id_b):
        tle, _, _ = lo.tle_object(nid)
        p = Propagator(tle)
        props.append(p)
        r, v = p.state(times)
        ecef = teme_to_ecef(r, v, jd_w + jd_f)[0]
        period_s = 86400.0 / (float(tle.line2[52:63]) or 15.0)
        ot = np.datetime64(tca.astimezone(timezone.utc).replace(tzinfo=None), "ns") + (np.linspace(-period_s / 2, period_s / 2, 181) * 1e9).astype("timedelta64[ns]")
        ow, of = julian_date_split(ot)
        ro, vo = p.state(ot)
        out["objects"].append({"norad_id": nid, "name": tle.label, "kind": _kind_of(cat, nid),
                               "ecef_km": np.round(ecef, 4).tolist(),
                               "orbit_ecef_km": np.round(teme_to_ecef(ro, vo, ow + of)[0], 2).tolist()})

    def state(p):
        return lambda s: p.state(t0 + (np.asarray(s, float) * 1e9).astype("timedelta64[ns]"))
    found = find_approaches(state(props[0]), state(props[1]), before_s + after_s, step_s=5.0, max_results=1)
    if found:
        a = found[0]
        out["engine"] = {"tca_utc": start + timedelta(seconds=a.t_s), "miss_distance_km": a.miss_distance_km,
                         "relative_speed_km_s": a.relative_speed_km_s}
    return out
