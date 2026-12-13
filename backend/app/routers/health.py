from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.app.deps import get_db, get_model
from backend.app.models import Event
from backend.app.schemas import Health
from backend.app.services.model_service import ModelService

router = APIRouter(tags=["health"])


@router.get("/health", response_model=Health, summary="Service, database and model status")
def health(db: Session = Depends(get_db), model: ModelService = Depends(get_model)) -> Health:
    try:
        n, database = int(db.scalar(select(func.count()).select_from(Event)) or 0), "ok"
    except SQLAlchemyError:
        n, database = None, "unavailable"
    version, error = model.status()
    return Health(status="ok" if database == "ok" and version else "degraded", database=database,
                  model_version=version, model_error=error, n_events=n)
