"""Runtime settings, read from ``SW5_*`` environment variables (see ``.env.example``).

| variable               | default                                   | meaning                                            |
|------------------------|-------------------------------------------|----------------------------------------------------|
| ``SW5_DATABASE_URL``   | SQLite file ``data/app/sw5.sqlite``       | any SQLAlchemy URL, e.g. ``postgresql+psycopg://`` |
| ``SW5_MODEL_DIR``      | ``ml/saved_models``                       | where model packages live                          |
| ``SW5_MODEL_VERSION``  | the ``LATEST`` pointer                    | pin a package version                              |
| ``SW5_EXPERIMENTS_DIR``| ``data/experiments``                      | Phase 3-5 result tables for the Models page        |
| ``SW5_CORS_ORIGINS``   | the Vite dev server                       | comma-separated allowed origins                    |
| ``SW5_API_KEY``        | unset (writes open)                       | when set, write endpoints need ``X-API-Key``       |
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ml.config import REPO_ROOT

DEFAULT_SQLITE = REPO_ROOT / "data" / "app" / "sw5.sqlite"


def _csv(value: str) -> tuple[str, ...]:
    return tuple(s.strip() for s in value.split(",") if s.strip())


@dataclass(frozen=True)
class Settings:
    database_url: str = f"sqlite:///{DEFAULT_SQLITE.as_posix()}"
    model_dir: Path = REPO_ROOT / "ml" / "saved_models"
    model_version: str | None = None
    experiments_dir: Path = REPO_ROOT / "data" / "experiments"
    cors_origins: tuple[str, ...] = ("http://localhost:5173", "http://127.0.0.1:5173")
    api_key: str | None = None
    max_cdms_per_request: int = 500

    @classmethod
    def from_env(cls) -> "Settings":
        env, d = os.environ, cls()
        return cls(
            database_url=env.get("SW5_DATABASE_URL") or d.database_url,
            model_dir=Path(env.get("SW5_MODEL_DIR") or d.model_dir),
            model_version=env.get("SW5_MODEL_VERSION") or None,
            experiments_dir=Path(env.get("SW5_EXPERIMENTS_DIR") or d.experiments_dir),
            cors_origins=_csv(env["SW5_CORS_ORIGINS"]) if env.get("SW5_CORS_ORIGINS") else d.cors_origins,
            api_key=env.get("SW5_API_KEY") or None,
        )


@lru_cache
def get_settings() -> Settings:
    return Settings.from_env()
