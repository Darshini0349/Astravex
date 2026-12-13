"""FastAPI application factory.

Run locally::

    uvicorn backend.app.main:create_app --factory --reload

Interactive API documentation is served at ``/api/docs``.
"""
from __future__ import annotations

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.db import Database
from backend.app.routers import ALL
from backend.app.services.cdm_input import CDMInputError
from backend.app.services.model_service import ModelService, ModelUnavailable
from backend.app.settings import Settings, get_settings
from ml.config import load_config

API_VERSION = "1.0.0"
DESCRIPTION = """
Collision-risk forecasting for satellite conjunctions (SW-5).

* **Events** – ESA Kelvins conjunction events with their CDM history and the model's current prediction.
* **Predict** – score a CDM history: P(high risk), a conformal interval for the final log10 Pc, an out-of-distribution
  check and a three-way recommendation (MANOEUVRE / NO-MANOEUVRE / REVIEW REQUIRED), with TreeSHAP reasons.
* **Orbital** – supplementary SGP4 screening of two public TLEs with an indicative Pc (assumed covariance).

Recommendations support, and never replace, an operator's decision.
"""


def create_app(settings: Settings | None = None, model: ModelService | None = None,
               database: Database | None = None) -> FastAPI:
    settings = settings or get_settings()
    db = database or Database(settings.database_url)
    db.create_all()

    app = FastAPI(title="SW-5 Collision Risk API", version=API_VERSION, description=DESCRIPTION,
                  docs_url="/api/docs", redoc_url=None, openapi_url="/api/openapi.json")
    app.state.settings, app.state.db, app.state.cfg = settings, db, load_config()
    app.state.model = model or ModelService(settings.model_dir, settings.model_version)
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_methods=["GET", "POST", "DELETE"],
                       allow_headers=["Content-Type", "X-API-Key"])
    for router in ALL:
        app.include_router(router, prefix="/api")
    import os

    from backend.app.services import alerts as alert_service
    app.state.alert_thread = alert_service.start_background(db, float(os.environ.get("SW5_ALERT_INTERVAL_S", "0") or 0))
    if os.environ.get("SW5_INSPECTOR_WARM", "1") == "1" and os.environ.get("SW5_ALERT_INTERVAL_S", "0") not in ("", "0"):
        from sqlalchemy import select

        from backend.app.models import WatchItem
        from backend.app.services import inspector

        def watched():
            try:
                with db.session() as s:
                    return [w.norad_id for w in s.scalars(select(WatchItem)).all()]
            except Exception:  # noqa: BLE001
                return []
        app.state.inspector_thread = inspector.warm(watched)

    @app.exception_handler(CDMInputError)
    async def _bad_cdms(_: Request, exc: CDMInputError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(ModelUnavailable)
    async def _no_model(_: Request, exc: ModelUnavailable) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content={"detail": str(exc)})

    return app
