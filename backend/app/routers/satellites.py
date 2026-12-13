"""Satellite Inspector: search, one object's details and 48 h collision risk, its nearest objects now, distances
over time, the most at-risk satellites, and a watch list."""
from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Path, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.deps import get_db, require_api_key
from backend.app.models import WatchItem
from backend.app.routers import orbital
from backend.app.services import inspector
from backend.app.services import live_orbits as lo

router = APIRouter(tags=["satellite inspector"])
NoradId = Path(..., ge=1, le=999_999_999)


def _guard(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except lo.ObjectNotFound as e:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Satellite not found: {e}") from None
    except lo.LiveDataError as e:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(e)) from None
    except ValueError as e:
        raise HTTPException(422, str(e)) from None


@router.get("/satellites/search", summary="Autocomplete by name or NORAD ID (optionally by SATCAT owner, e.g. IND)")
def search(q: str = Query("", max_length=60), owner: str | None = Query(None, max_length=40), limit: int = Query(20, ge=1, le=200)):
    return {"items": _guard(inspector.search, q, owner, limit)}


@router.get("/satellites/pair-track", summary="Both objects' SGP4 positions every second around a predicted closest approach")
def pair_track(a: int = Query(..., ge=1, le=999_999_999), b: int = Query(..., ge=1, le=999_999_999),
               tca_utc: datetime = Query(..., description="predicted time of closest approach"),
               before_s: float = Query(600.0, ge=10, le=3600), after_s: float = Query(120.0, ge=10, le=3600),
               step_s: float = Query(1.0, ge=0.5, le=30)):
    return _guard(inspector.pair_track, a, b, tca_utc, before_s, after_s, step_s)


@router.get("/satellites/at-risk", summary="Satellites with the highest Pc in the next hours (from SOCRATES)")
def at_risk(hours: float = Query(48.0, gt=0, le=168), limit: int = Query(10, ge=1, le=50)):
    return {"hours": hours, "items": _guard(inspector.at_risk, hours, limit)}


@router.get("/watchlist", summary="Watched satellites with their 48 h status")
def watchlist(db: Session = Depends(get_db)):
    items = db.scalars(select(WatchItem).order_by(WatchItem.added_at)).all()
    return {"items": [{"norad_id": w.norad_id, "name": w.name, "added_at": w.added_at, **inspector.status_for(w.norad_id)} for w in items]}


@router.post("/watchlist/{norad_id}", dependencies=[Depends(require_api_key)], summary="Watch a satellite")
def watch(norad_id: int = NoradId, db: Session = Depends(get_db)):
    tle, _, _ = _guard(lo.tle_object, norad_id)
    if db.get(WatchItem, norad_id) is None:
        db.add(WatchItem(norad_id=norad_id, name=tle.label))
        db.commit()
    return {"ok": True, "norad_id": norad_id}


@router.delete("/watchlist/{norad_id}", dependencies=[Depends(require_api_key)], summary="Stop watching a satellite")
def unwatch(norad_id: int = NoradId, db: Session = Depends(get_db)):
    w = db.get(WatchItem, norad_id)
    if w is not None:
        db.delete(w)
        db.commit()
    return {"ok": True, "norad_id": norad_id}


@router.get("/satellites/{norad_id}", summary="One satellite: catalogue facts, orbit, state now and TLE age")
def details(norad_id: int = NoradId):
    s = orbital.live_satellite(norad_id, None).model_dump()
    cat, _ = _guard(lo.sky_catalog)
    age = lo.epoch_ages([norad_id]).get(norad_id)
    if age is None:
        age = (datetime.now(timezone.utc) - s["epoch_utc"]).total_seconds() / 86400
    launched = s.get("launch_date")
    years = (datetime.now(timezone.utc).date() - launched).days / 365.25 if launched else None
    return {**s, "kind": inspector._kind_of(cat, norad_id), "tle_age_days": age,
            "low_confidence": age > lo.LOW_CONFIDENCE_DAYS, "years_in_orbit": years}


@router.get("/satellites/{norad_id}/risk", summary="48 h risk summary and close approaches against every tracked object")
def risk(norad_id: int = NoradId, hours: float = Query(48.0, gt=0, le=168)):
    return _guard(inspector.risk, norad_id, hours)


@router.get("/satellites/{norad_id}/nearest", summary="The objects nearest to it right now (KD-tree)")
def nearest(norad_id: int = NoradId, n: int = Query(10, ge=1, le=50)):
    return _guard(inspector.nearest, norad_id, n)


@router.get("/satellites/{norad_id}/timeline", summary="Distance to its riskiest objects over time")
def timeline(norad_id: int = NoradId, hours: float = Query(48.0, gt=0, le=48),
             extra: int | None = Query(None, ge=1, le=999_999_999, description="also include this object (pair detail)")):
    return _guard(inspector.timeline, norad_id, hours, extra=extra)

