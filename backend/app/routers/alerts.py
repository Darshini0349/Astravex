"""Dashboard alerts: list with unread count, mark read, run a check, send a test alert."""
from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from backend.app.deps import get_db, require_api_key
from backend.app.models import Alert
from backend.app.services import alerts as service

router = APIRouter(tags=["alerts"])


class AlertOut(BaseModel):
    id: int
    norad_id_1: int
    name_1: str
    norad_id_2: int
    name_2: str
    tca_utc: datetime
    miss_distance_km: float
    relative_speed_km_s: float
    pc: float
    ai_risk: float | None
    recommendation: str
    is_test: bool
    read: bool
    telegram_sent: bool
    created_at: datetime
    link: str


class AlertsOut(BaseModel):
    unread: int
    total: int
    telegram: bool
    items: list[AlertOut]


def _out(a: Alert) -> AlertOut:
    return AlertOut(**{c: getattr(a, c) for c in AlertOut.model_fields if c != "link"}, link=f"/orbit?sat={a.norad_id_1}")


@router.get("/alerts", response_model=AlertsOut, summary="Alerts, newest first, with the unread count")
def list_alerts(limit: int = Query(50, ge=1, le=500), db: Session = Depends(get_db)):
    unread = db.scalar(select(func.count()).select_from(Alert).where(Alert.read.is_(False))) or 0
    total = db.scalar(select(func.count()).select_from(Alert)) or 0
    rows = db.scalars(select(Alert).order_by(Alert.read, Alert.tca_utc).limit(limit)).all()
    return AlertsOut(unread=unread, total=total, telegram=service.telegram_configured(), items=[_out(a) for a in rows])


@router.post("/alerts/read", summary="Mark every alert as read")
def mark_read(db: Session = Depends(get_db)):
    db.execute(update(Alert).where(Alert.read.is_(False)).values(read=True))
    db.commit()
    return {"ok": True}


@router.post("/alerts/check", dependencies=[Depends(require_api_key)], summary="Check live data for new alerts now")
def run_check(db: Session = Depends(get_db)):
    return service.check(db)


@router.post("/alerts/test", response_model=AlertOut, dependencies=[Depends(require_api_key)],
             summary="Send a test alert to the dashboard (and Telegram, if configured)")
def send_test(db: Session = Depends(get_db)):
    return _out(service.send_test(db))
