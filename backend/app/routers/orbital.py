"""Supplementary orbit geometry from public TLEs (never ESA data, which carries no orbital elements)."""
from __future__ import annotations

from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone

import numpy as np
from fastapi import APIRouter, HTTPException, Path, Query, Response, status

from backend.app.schemas import (ConjunctionRequest, ConjunctionResponse, ExampleTLEs, LiveConjunctionOut, LiveReportOut, ReportBucket,
                                 LiveConjunctionsOut, LiveSatelliteOut, LiveSatellitesOut, LiveScreenOut, LiveTLEOut,
                                 SatelliteState, SatelliteTrack)
from backend.app.services import bridge, live_orbits
from orbital_engine import sky
from orbital_engine.propagation import TLE, PropagationError, TLEError, parse_tle
from orbital_engine.propagation.tle import checksum
from orbital_engine.regimes import orbit_from_tle
from orbital_engine.supplementary import DISCLAIMER, screen_pair

router = APIRouter(tags=["orbital"])

# Vanguard 1, the first case of the published SGP4 verification set (Vallado et al. 2006, AIAA 2006-6753)
VANGUARD = ("1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753",
            "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667")


def _synthetic_copy() -> str:
    """Vanguard 1 with the inclination raised by 0.1 deg: a made-up companion whose orbit plane crosses Vanguard's."""
    body = VANGUARD[1][:8] + f"{34.2682 + 0.1:8.4f}" + VANGUARD[1][16:68]
    return f"SYNTHETIC COMPANION (not a real object)\n{VANGUARD[0]}\n{body}{checksum(body)}"


@router.get("/orbital/example", response_model=ExampleTLEs, summary="A demonstration TLE pair")
def example() -> ExampleTLEs:
    tle = parse_tle("\n".join(VANGUARD))
    return ExampleTLEs(tle_a="VANGUARD 1\n" + "\n".join(VANGUARD), tle_b=_synthetic_copy(),
                       start_utc=(tle.epoch - timedelta(minutes=30)).replace(microsecond=0), duration_h=6.0,
                       note="Vanguard 1 (SGP4 verification case, epoch 2000-06-27) and a synthetic companion in a plane "
                            "tilted by 0.1 deg. Paste current public TLEs (e.g. from CelesTrak) to screen real objects.")


@router.post("/orbital/conjunction", response_model=ConjunctionResponse,
             summary="Closest approaches of two TLE objects with an indicative Pc")
def conjunction(body: ConjunctionRequest) -> ConjunctionResponse:
    try:
        a, b = parse_tle(body.tle_a), parse_tle(body.tle_b)
        start = body.start_utc or a.epoch
        out = screen_pair(a, b, start, duration_h=body.duration_h, step_s=body.step_s,
                          sigma_rtn_km=body.sigma_rtn_km, hard_body_radius_km=body.hard_body_radius_km)
    except TLEError as e:
        raise HTTPException(422, f"invalid TLE: {e}") from None
    except (PropagationError, ValueError) as e:
        raise HTTPException(422, str(e)) from None
    return ConjunctionResponse(**out)


# ------------------------------------------------------------------------------------------------ live public data


@router.get("/orbital/live/tle", response_model=LiveTLEOut, summary="Today's TLE of one object from CelesTrak")
def live_tle(norad_id: int = Query(..., ge=1, le=999_999_999, description="NORAD catalogue number, e.g. 25544 (ISS)")):
    try:
        return LiveTLEOut(**asdict(live_orbits.fetch_tle(norad_id)))
    except live_orbits.ObjectNotFound as e:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(e)) from None
    except live_orbits.LiveDataError as e:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(e)) from None


@router.get("/orbital/live/conjunctions", response_model=LiveConjunctionsOut,
            summary="Upcoming conjunctions from CelesTrak SOCRATES, of all objects or of one")
def live_conjunctions(limit: int = Query(20, ge=1, le=100),
                      norad_id: int | None = Query(None, ge=1, le=999_999_999, description="only this object's")):
    try:
        rows, fetched = (live_orbits.conjunctions_for(norad_id, limit) if norad_id
                         else live_orbits.fetch_conjunctions(limit))
    except live_orbits.LiveDataError as e:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(e)) from None
    orbits = live_orbits.catalogue_orbits({i for c in rows for i in (c.norad_id_1, c.norad_id_2)})
    return LiveConjunctionsOut(
        fetched_utc=fetched,
        items=[LiveConjunctionOut(**asdict(c), orbit_1=orbits.get(c.norad_id_1), orbit_2=orbits.get(c.norad_id_2))
               for c in rows],
        note="SOCRATES screens public TLEs; its probabilities are CelesTrak's, not this project's ML model. "
             "Past approaches, docked objects and objects without public TLEs (NORAD 100000 and up) are left out.")


@router.get("/orbital/live/report", response_model=LiveReportOut,
            summary="Every upcoming SOCRATES approach sorted into manoeuvre / review / no manoeuvre")
def live_report(per_bucket: int = Query(50, ge=1, le=500), hours: float = Query(48.0, gt=0, le=168)):
    try:
        buckets, total, fetched = live_orbits.conjunction_report(per_bucket, hours)
    except live_orbits.LiveDataError as e:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(e)) from None
    out_buckets = []
    for n, c, rows, pcs in buckets:
        items = [_conjunction_out(r, pc) for r, pc in zip(rows, pcs)]
        out_buckets.append(ReportBucket(recommendation=n, count=c, items=items, pc_estimates=pcs))
    return LiveReportOut(
        fetched_utc=fetched, total=total, hours=hours, catalog_fetched_utc=live_orbits.catalog_fetched_utc(),
        ai_model=bridge.model_version(), buckets=out_buckets,
        note="Probability estimated from the miss distance with an assumed uncertainty (σ = 100 / 300 / 100 m per "
             "object, 10 m hard-body radius), because public TLEs carry no covariance: Manoeuvre at Pc ≥ 1e-4 (closer "
             "than about 0.46 km), review at Pc ≥ 1e-6 (about 0.79 km). AI risk comes from a bridge model trained on "
             "ESA history with only the features live screening can compute.")


def _conjunction_out(r, pc: float | None) -> LiveConjunctionOut:
    ages = live_orbits.epoch_ages([r.norad_id_1, r.norad_id_2])
    a1, a2 = ages.get(r.norad_id_1), ages.get(r.norad_id_2)
    low = any(a is None or a > live_orbits.LOW_CONFIDENCE_DAYS for a in (a1, a2))
    ai = bridge.score_conjunction(r, pc)
    return LiveConjunctionOut(**asdict(r), tle_age_days_1=a1, tle_age_days_2=a2, low_confidence=low, pc_estimate=pc,
                              ai_risk=ai[0] if ai else None, ai_reasons=ai[1] if ai else [])


# ------------------------------------------------------------------------------------------------ live globe

MAX_EPOCH_GAP = timedelta(days=30)  # SGP4 errors grow by ~1-3 km per day: further from the elements is not shown


def _utc_or_now(t: datetime | None) -> datetime:
    if t is None:
        return datetime.now(timezone.utc)
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


def _near(start: datetime, epoch: datetime, what: str) -> None:
    if abs(start - epoch) > MAX_EPOCH_GAP:
        raise HTTPException(422, f"{start.isoformat()} is more than {MAX_EPOCH_GAP.days} days from the {what}; "
                                 "SGP4 positions would be meaningless there")


def _catalog() -> tuple[live_orbits.LiveCatalog, str | None]:
    try:
        return live_orbits.sky_catalog()
    except live_orbits.LiveDataError as e:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(e)) from None


def _intl_designator(tle: TLE) -> str | None:
    """International designator from TLE line 1 (columns 10-17), e.g. 98067A -> 1998-067A."""
    f = tle.line1[9:17].strip()
    if len(f) < 6 or not f[:5].isdigit():
        return None
    yy = int(f[:2])
    return f"{1900 + yy if yy >= 57 else 2000 + yy}-{f[2:5]}{f[5:]}"


@router.get("/orbital/live/satellites", response_model=LiveSatellitesOut,
            summary="Every object of the live sky: names, orbit regimes and object kinds")
def live_satellites():
    cat, hint = _catalog()
    s = cat.sats
    full = cat.source == "spacetrack"
    return LiveSatellitesOut(
        source="Space-Track.org GP (every tracked object in orbit)" if full else "CelesTrak GP (group: active)",
        full_catalogue=full, hint=hint, catalog=cat.version, fetched_utc=cat.fetched_utc, count=len(s),
        norad_ids=s.norad_ids.tolist(), names=[t.label for t in s.tles], regimes=[o["regime"] for o in s.orbits],
        kinds=live_orbits.object_kinds(cat),
        note=f"Today's public elements of {len(s):,} "
             f"{'tracked objects: payloads, rocket bodies and debris' if full else 'active satellites'} (median "
             f"element epoch {s.median_epoch:%Y-%m-%d %H:%M} UTC)."
             + ("" if full else " Debris, rocket bodies and dead satellites are not in this group."))


@router.get("/orbital/live/positions", response_class=Response,
            summary="Earth-fixed positions of every active satellite on a time grid (binary float32)",
            responses={200: {"content": {"application/octet-stream": {}},
                             "description": "little-endian float32 [steps][satellites][x, y, z] in km, satellites in "
                                            "the order of /orbital/live/satellites (same X-SW5-Catalog); NaN where "
                                            "SGP4 fails"}})
def live_positions(start_utc: datetime | None = Query(None, description="first grid time; default: now"),
                   step_s: float = Query(60.0, ge=10, le=600), steps: int = Query(16, ge=2, le=61)):
    cat, _ = _catalog()
    start = _utc_or_now(start_utc)
    _near(start, cat.sats.median_epoch, "catalogue's element epochs")
    t0 = np.datetime64(start.replace(tzinfo=None), "ns")
    times = t0 + (np.arange(steps) * step_s * 1e9).astype("timedelta64[ns]")
    data = cat.sats.positions_ecef(times).astype("<f4").tobytes()
    return Response(content=data, media_type="application/octet-stream", headers={
        "X-SW5-Catalog": cat.version, "X-SW5-Start-Utc": start.isoformat(), "X-SW5-Step-S": f"{step_s:g}",
        "X-SW5-Steps": str(steps), "X-SW5-Count": str(len(cat.sats)), "Cache-Control": "no-store"})


@router.get("/orbital/live/satellites/{norad_id}", response_model=LiveSatelliteOut,
            summary="One object: catalogue facts, its state now and its next orbit")
def live_satellite(norad_id: int = Path(..., ge=1, le=999_999_999),
                   at: datetime | None = Query(None, description="state and track start; default: now")):
    try:
        tle, fetched, in_catalog = live_orbits.tle_object(norad_id)
    except live_orbits.ObjectNotFound as e:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(e)) from None
    except live_orbits.LiveDataError as e:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(e)) from None
    start = _utc_or_now(at)
    _near(start, tle.epoch, "element epoch")
    try:
        tr = sky.track(tle, start)
    except PropagationError as e:
        raise HTTPException(422, f"SGP4 cannot propagate this object ({e}); it may have decayed") from None
    entry = live_orbits.catalogue_entry(norad_id)
    orbit = orbit_from_tle(tle)
    try:
        launched = date.fromisoformat(entry.launch_date) if entry and entry.launch_date else None
    except ValueError:
        launched = None
    return LiveSatelliteOut(
        norad_id=norad_id, name=tle.label, in_catalog=in_catalog,
        intl_designator=(entry.object_id if entry and entry.object_id else None) or _intl_designator(tle),
        object_type=live_orbits.OBJECT_TYPES.get(entry.object_type, entry.object_type or None) if entry else None,
        ops_status=live_orbits.OPS_STATUS.get(entry.ops_status, entry.ops_status or None) if entry else None,
        owner=(entry.owner or None) if entry else None, launch_date=launched,
        launch_site=(entry.launch_site or None) if entry else None,
        orbit=orbit, revs_per_day=round(1440.0 / orbit["period_min"], 4),
        tle=f"{tle.label}\n{tle.line1}\n{tle.line2}", epoch_utc=tle.epoch, fetched_utc=fetched,
        state=SatelliteState(time_utc=start, lat_deg=tr["lat_deg"][0], lon_deg=tr["lon_deg"][0],
                             alt_km=tr["alt_km"][0], speed_km_s=tr["speed_km_s"][0], sunlit=tr["sunlit"][0]),
        track=SatelliteTrack(**tr))


@router.get("/orbital/live/screen", response_model=LiveScreenOut,
            summary="Closest approaches of one object to every active satellite (this project's SGP4 screen)")
def live_screen(norad_id: int = Query(..., ge=1, le=999_999_999), hours: float = Query(48.0, gt=0, le=72),
                start_utc: datetime | None = Query(None, description="window start; default: now")):
    try:
        if start_utc is not None:
            live_orbits.sky_catalog()
            tle, _, _ = live_orbits.tle_object(norad_id)
            _near(_utc_or_now(start_utc), tle.epoch, "element epoch")
        out = live_orbits.screen_object(norad_id, hours, _utc_or_now(start_utc) if start_utc else None)
    except live_orbits.ObjectNotFound as e:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(e)) from None
    except live_orbits.LiveDataError as e:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(e)) from None
    except (PropagationError, ValueError) as e:
        raise HTTPException(422, str(e)) from None
    approaches = out["approaches"]
    if start_utc is None:  # the live screen starts on a ten-minute boundary: drop approaches already past
        now = datetime.now(timezone.utc)
        approaches = [a for a in approaches if a["tca_utc"] > now]
    found = out["found"] - (len(out["approaches"]) - len(approaches))
    ages = live_orbits.epoch_ages([a["norad_id"] for a in approaches] + [norad_id])
    own = ages.get(norad_id)
    annotated = []
    for a in approaches:
        age = ages.get(a["norad_id"])
        ai = bridge.score_approach(a, out["primary"])
        annotated.append({**a, "tle_age_days": age,
                          "low_confidence": any(x is None or x > live_orbits.LOW_CONFIDENCE_DAYS for x in (age, own)),
                          "ai_risk": ai[0] if ai else None, "ai_reasons": ai[1] if ai else []})
    approaches = annotated
    count = f"{'At least ' if not out['complete'] else ''}{found:,} approach{'' if found == 1 else 'es'}"
    sig = " / ".join(f"{s * 1000:g}" for s in out["assumptions"]["sigma_rtn_km"])
    full = out.get("source") == "spacetrack"
    pool = "tracked objects (debris, rocket bodies and dead satellites included)" if full else "active satellites"
    return LiveScreenOut(
        **{**out, "approaches": approaches, "found": found, "catalog_fetched_utc": live_orbits.catalog_fetched_utc(),
           "ai_model": bridge.model_version(), "source": "this project's SGP4 screen against "
           + ("every object Space-Track tracks" if full else "CelesTrak's active satellites")},
        note=f"{count if found else 'No approach'} within {out['report_km']:g} km in the next {out['duration_h']:g} h, "
             f"from a check against all {out['candidates']:,} of the {out['catalogue_size']:,} {pool} whose "
             "orbits reach this one's altitudes (the rest never come that close). "
             + ("" if full else "Debris, rocket bodies and dead satellites are not in CelesTrak's active group; "
                                "the SOCRATES tab includes them. ")
             + f"Pc assumes σ = {sig} m (radial / in-track / cross-track) per object and a "
             f"{out['assumptions']['hard_body_radius_km'] * 1000:g} m hard-body radius.",
        disclaimer=DISCLAIMER)


@router.get("/orbital/bridge", summary="The bridge model (AI risk on live data): its evaluation and limits")
def bridge_summary():
    s = bridge.summary()
    if s is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "the bridge model package is not installed")
    return s
