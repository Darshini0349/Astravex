"""Read queries behind the dashboard: event list, event detail, overview statistics."""
from __future__ import annotations

import numpy as np
from sqlalchemy import and_, exists, func, or_, select
from sqlalchemy.orm import Session, aliased, selectinload

from backend.app.models import Event, Prediction, Review

RECOMMENDATIONS = ("MANOEUVRE", "REVIEW REQUIRED", "NO-MANOEUVRE")
HIST_EDGES = [float(x) for x in np.arange(-10.0, 0.01, 0.5)]
ESA_ORBIT_REASON = ("ESA Kelvins CDMs are anonymised: they carry no NORAD IDs, epochs or state vectors, so these "
                    "objects cannot be placed on an orbit. Use the Orbit lab with public TLEs for orbit geometry.")
USER_ORBIT_REASON = "No orbital elements were submitted with this event."


def _current():
    return aliased(Prediction, name="cur")


def _like(q: str) -> str:
    return "%" + q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def summary(ev: Event, p: Prediction | None, last_review: str | None = None) -> dict:
    d = {k: getattr(ev, k) for k in ("id", "event_key", "source", "label", "mission_id", "n_cdms", "n_input_cdms",
                                     "eligible", "final_log10_pc", "high_risk", "latest_input_log10_pc",
                                     "latest_input_time_to_tca", "chaser_object_type")}
    if p is not None:
        d.update({k: getattr(p, k) for k in ("recommendation", "p_high_risk", "predicted_log10_pc", "interval_low",
                                             "interval_high", "ood", "scoring_mode")})
    d["last_review_decision"] = last_review
    return d


def _last_reviews(session: Session, event_ids: list[int]) -> dict[int, str]:
    if not event_ids:
        return {}
    rows = session.execute(select(Review.event_id, Review.decision).where(Review.event_id.in_(event_ids))
                           .order_by(Review.created_at, Review.id)).all()
    return {e: d for e, d in rows}  # later rows overwrite earlier ones


def event_page(session: Session, *, limit: int, offset: int, recommendation: str | None = None,
               high_risk: bool | None = None, source: str | None = None, mission_id: int | None = None,
               reviewed: bool | None = None, q: str | None = None, sort: str = "p_high_risk") -> tuple[int, list[dict]]:
    cur = _current()
    stmt = select(Event, cur).outerjoin(cur, and_(cur.event_id == Event.id, cur.is_current.is_(True)))
    if recommendation == "UNSCORED":
        stmt = stmt.where(cur.id.is_(None))
    elif recommendation:
        stmt = stmt.where(cur.recommendation == recommendation)
    if high_risk is not None:
        stmt = stmt.where(Event.high_risk.is_(high_risk))
    if source:
        stmt = stmt.where(Event.source.like("esa%") if source == "esa" else Event.source == source)
    if mission_id is not None:
        stmt = stmt.where(Event.mission_id == mission_id)
    if reviewed is not None:
        has = exists(select(Review.id).where(Review.event_id == Event.id))
        stmt = stmt.where(has if reviewed else ~has)
    if q:
        stmt = stmt.where(or_(Event.event_key.ilike(_like(q), escape="\\"), Event.label.ilike(_like(q), escape="\\")))
    total = session.scalar(select(func.count()).select_from(stmt.order_by(None).subquery()))
    order = {"p_high_risk": [cur.p_high_risk.desc().nulls_last()],
             "predicted": [cur.predicted_log10_pc.desc().nulls_last()],
             "latest": [Event.latest_input_log10_pc.desc().nulls_last()],
             "recent": [Event.created_at.desc()]}[sort]
    rows = session.execute(stmt.order_by(*order, Event.id).limit(limit).offset(offset)).all()
    reviews = _last_reviews(session, [ev.id for ev, _ in rows])
    return int(total or 0), [summary(ev, p, reviews.get(ev.id)) for ev, p in rows]


def event_detail(session: Session, event_id: int) -> tuple[Event, Prediction | None] | None:
    ev = session.scalar(select(Event).where(Event.id == event_id)
                        .options(selectinload(Event.cdms), selectinload(Event.reviews)))
    if ev is None:
        return None
    p = session.scalar(select(Prediction).where(Prediction.event_id == event_id, Prediction.is_current.is_(True))
                       .options(selectinload(Prediction.explanation), selectinload(Prediction.model_version)))
    return ev, p


def review_queue_count(session: Session) -> int:
    cur = _current()
    stmt = (select(func.count()).select_from(Event)
            .join(cur, and_(cur.event_id == Event.id, cur.is_current.is_(True)))
            .where(cur.recommendation == "REVIEW REQUIRED", ~exists(select(Review.id).where(Review.event_id == Event.id))))
    return int(session.scalar(stmt) or 0)


def overview(session: Session) -> dict:
    count = lambda *w: int(session.scalar(select(func.count()).select_from(Event).where(*w)) or 0)  # noqa: E731
    rec = dict(session.execute(select(Prediction.recommendation, func.count())
                               .where(Prediction.is_current.is_(True)).group_by(Prediction.recommendation)).all())
    modes = dict(session.execute(select(Prediction.scoring_mode, func.count())
                                 .where(Prediction.is_current.is_(True)).group_by(Prediction.scoring_mode)).all())
    pts = session.execute(select(Prediction.predicted_log10_pc, Prediction.recommendation)
                          .where(Prediction.is_current.is_(True), Prediction.predicted_log10_pc.is_not(None))).all()
    edges = np.array(HIST_EDGES)
    hist = {}
    for r in RECOMMENDATIONS:
        v = np.array([x for x, rr in pts if rr == r], float)
        hist[r] = np.histogram(np.clip(v, edges[0], edges[-1]), bins=edges)[0].astype(int).tolist()
    outcome = session.execute(
        select(Prediction.recommendation, Event.high_risk, func.count())
        .join(Event, Event.id == Prediction.event_id)
        .where(Prediction.is_current.is_(True), Prediction.scoring_mode == "out_of_fold", Event.high_risk.is_not(None))
        .group_by(Prediction.recommendation, Event.high_risk)).all()
    return {
        "n_events": count(), "n_eligible": count(Event.eligible.is_(True)),
        "n_high_risk": count(Event.high_risk.is_(True)), "n_scored": int(sum(rec.values())),
        "n_reviews": int(session.scalar(select(func.count()).select_from(Review)) or 0),
        "review_queue": review_queue_count(session),
        "recommendation_counts": {r: int(rec.get(r, 0)) for r in RECOMMENDATIONS},
        "scoring_modes": {k: int(v) for k, v in modes.items()},
        "predicted_histogram": {"edges": HIST_EDGES, "counts": hist},
        "outcome": [{"recommendation": r, "high_risk": bool(h), "count": int(n)} for r, h, n in outcome],
    }


def orbit_availability(ev: Event) -> dict:
    return {"available": False, "reason": USER_ORBIT_REASON if ev.source == "user" else ESA_ORBIT_REASON}
