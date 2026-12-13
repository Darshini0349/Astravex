from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.app.deps import get_settings
from backend.app.services.reports import experiment_tables
from backend.app.settings import Settings

router = APIRouter(tags=["reports"])


@router.get("/reports/metrics", summary="Pooled evaluation tables of Phases 3-5 (empty phases are omitted)")
def metrics(settings: Settings = Depends(get_settings)) -> dict:
    return {"phases": experiment_tables(settings.experiments_dir)}
