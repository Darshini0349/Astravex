from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.deps import get_db, get_model
from backend.app.schemas import OverviewStats
from backend.app.services import queries
from backend.app.services.model_service import ModelService, ModelUnavailable

router = APIRouter(tags=["stats"])


@router.get("/stats/overview", response_model=OverviewStats, summary="Counts, triage outcome and model headline")
def overview(db: Session = Depends(get_db), model: ModelService = Depends(get_model)) -> OverviewStats:
    data = queries.overview(db)
    try:
        pkg = model.package
        data.update(model_version=pkg.version, held_out=pkg.metadata.get("evaluation_held_out", {}))
    except ModelUnavailable:
        data.update(model_version=None, held_out={})
    return OverviewStats(**data)
