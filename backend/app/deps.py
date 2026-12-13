"""FastAPI dependencies: database session, model service, configuration, API key."""
from __future__ import annotations

import secrets
from collections.abc import Iterator

from fastapi import Header, HTTPException, Request, status
from sqlalchemy.orm import Session

from backend.app.db import Database
from backend.app.services.model_service import ModelService
from backend.app.settings import Settings
from ml.config import DataConfig


def get_db(request: Request) -> Iterator[Session]:
    db: Database = request.app.state.db
    with db.session() as session:
        yield session


def get_model(request: Request) -> ModelService:
    return request.app.state.model


def get_cfg(request: Request) -> DataConfig:
    return request.app.state.cfg


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def check_api_key(request: Request, supplied: str | None) -> None:
    key = request.app.state.settings.api_key
    if key and not secrets.compare_digest((supplied or "").encode(), key.encode()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing or invalid X-API-Key header")


def require_api_key(request: Request, x_api_key: str | None = Header(None)) -> None:
    check_api_key(request, x_api_key)
