from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.deps import get_db, get_model
from backend.app.models import ModelVersion
from backend.app.schemas import ModelsResponse, ModelVersionOut
from backend.app.services.model_service import ModelService, json_safe

router = APIRouter(tags=["models"])


@router.get("/models", response_model=ModelsResponse, summary="Loaded package, registered versions, packages on disk")
def models(db: Session = Depends(get_db), model: ModelService = Depends(get_model)) -> ModelsResponse:
    version, error = model.status()
    registered = db.scalars(select(ModelVersion).order_by(ModelVersion.registered_at.desc())).all()
    return ModelsResponse(loaded=json_safe(model.package.describe()) if version else None, load_error=error,
                          registered=[ModelVersionOut.model_validate(m) for m in registered],
                          available_on_disk=model.available_versions())
