from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.deps import get_cfg, get_db, require_api_key
from backend.app.models import Event, Prediction, Review, utcnow
from backend.app.schemas import (CDMOut, EventDetail, EventPage, EventSummary, ExplanationOut, OrbitAvailability,
                                 PredictionOut, ReviewIn, ReviewOut)
from backend.app.services import queries
from ml.config import DataConfig

router = APIRouter(tags=["events"])


def prediction_out(p: Prediction) -> PredictionOut:
    return PredictionOut.model_validate({**{c.key: getattr(p, c.key) for c in Prediction.__table__.columns},
                                         "model_version": p.model_version.version})


@router.get("/events", response_model=EventPage, summary="Events with their current prediction")
def list_events(
    db: Session = Depends(get_db),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    recommendation: Literal["MANOEUVRE", "NO-MANOEUVRE", "REVIEW REQUIRED", "UNSCORED"] | None = None,
    high_risk: bool | None = Query(None, description="ESA ground truth (eligible events only)"),
    source: Literal["esa", "esa_train", "esa_test", "user"] | None = None,
    mission_id: int | None = None,
    reviewed: bool | None = None,
    q: str | None = Query(None, max_length=64, description="substring of the event key or label"),
    sort: Literal["p_high_risk", "predicted", "latest", "recent"] = "p_high_risk",
) -> EventPage:
    total, items = queries.event_page(db, limit=limit, offset=offset, recommendation=recommendation,
                                      high_risk=high_risk, source=source, mission_id=mission_id, reviewed=reviewed,
                                      q=q, sort=sort)
    return EventPage(total=total, limit=limit, offset=offset, items=[EventSummary(**i) for i in items])


@router.get("/events/{event_id}", response_model=EventDetail, summary="One event: CDMs, prediction, explanation")
def get_event(event_id: int, db: Session = Depends(get_db), cfg: DataConfig = Depends(get_cfg)) -> EventDetail:
    found = queries.event_detail(db, event_id)
    if found is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"event {event_id} not found")
    ev, p = found
    last = ev.reviews[-1].decision if ev.reviews else None
    return EventDetail(
        event=EventSummary(**queries.summary(ev, p, last)),
        final_time_to_tca=ev.final_time_to_tca, tca_estimate=ev.tca_estimate, chaser_group=ev.chaser_group,
        cdms=[CDMOut.model_validate(c) for c in ev.cdms],
        prediction=prediction_out(p) if p else None,
        explanation=ExplanationOut.model_validate(p.explanation) if p and p.explanation else None,
        reviews=[ReviewOut.model_validate(r) for r in ev.reviews],
        orbit=OrbitAvailability(**queries.orbit_availability(ev)),
        cutoff_days=cfg.problem.cutoff_days, high_risk_threshold=cfg.problem.high_risk_log10_threshold)


@router.post("/events/{event_id}/reviews", response_model=ReviewOut, status_code=status.HTTP_201_CREATED,
             dependencies=[Depends(require_api_key)], summary="Record a human decision on an event")
def add_review(event_id: int, body: ReviewIn, db: Session = Depends(get_db)) -> ReviewOut:
    if db.get(Event, event_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"event {event_id} not found")
    pid = db.scalar(select(Prediction.id).where(Prediction.event_id == event_id, Prediction.is_current.is_(True)))
    review = Review(event_id=event_id, prediction_id=pid, reviewer=body.reviewer, decision=body.decision,
                    comment=body.comment.strip(), created_at=utcnow())
    db.add(review)
    db.commit()
    return ReviewOut.model_validate(review)


@router.get("/reviews", response_model=list[ReviewOut], summary="Most recent reviews")
def recent_reviews(db: Session = Depends(get_db), limit: int = Query(50, ge=1, le=200)) -> list[ReviewOut]:
    rows = db.scalars(select(Review).order_by(Review.created_at.desc(), Review.id.desc()).limit(limit)).all()
    return [ReviewOut.model_validate(r) for r in rows]
