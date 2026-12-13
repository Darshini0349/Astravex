"""Database administration.

Usage::

    python -m backend.app.cli init-db                 # create the tables
    python -m backend.app.cli load-esa [--limit N]     # ESA events + key CDM columns from the processed data
    python -m backend.app.cli score-esa [--mode oof]   # predictions + explanations for every loaded event
    python -m backend.app.cli bootstrap [--limit N]    # all of the above, skipping steps already done
    python -m backend.app.cli status                   # row counts

``score-esa --mode oof`` (default) fits five fold packages (~1 min each) so that every eligible event is scored by a
model that never saw it; ``--mode deployed`` uses the deployed package only (seconds, but in-sample for eligible events).
"""
from __future__ import annotations

import argparse
import sys
import time

from sqlalchemy import func, select

from backend.app.db import Database
from backend.app.models import CDM, Event, Explanation, ModelVersion, Prediction, Review
from backend.app.services import esa
from backend.app.services.model_service import ModelService, ModelUnavailable
from backend.app.settings import get_settings
from ml.config import load_config


def _log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} | {msg}", flush=True)


def counts(db: Database) -> dict[str, int]:
    with db.session() as s:
        return {m.__tablename__: int(s.scalar(select(func.count()).select_from(m)) or 0)
                for m in (Event, CDM, ModelVersion, Prediction, Explanation, Review)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m backend.app.cli", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init-db")
    p = sub.add_parser("load-esa")
    p.add_argument("--limit", type=int, default=None, help="load N events (all eligible high-risk ones first)")
    p.add_argument("--replace", action="store_true", help="delete loaded ESA events first")
    p = sub.add_parser("score-esa")
    p.add_argument("--mode", choices=["oof", "deployed"], default="oof")
    p = sub.add_parser("bootstrap")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--mode", choices=["oof", "deployed"], default="oof")
    sub.add_parser("status")
    args = ap.parse_args(argv)

    settings, cfg = get_settings(), load_config()
    db = Database(settings.database_url)
    db.create_all()
    model = ModelService(settings.model_dir, settings.model_version)
    _log(f"database: {db.engine.url.render_as_string(hide_password=True)}")
    try:
        if args.cmd == "load-esa" or args.cmd == "bootstrap":
            with db.transaction() as s:
                esa.load_esa(s, cfg, limit=args.limit, replace=getattr(args, "replace", False), log=_log)
        if args.cmd == "score-esa" or args.cmd == "bootstrap":
            with db.session() as s:
                scored = s.scalar(select(func.count()).select_from(Prediction)) or 0
            if args.cmd == "bootstrap" and scored:
                _log(f"{scored} predictions already stored: scoring skipped (run score-esa to rescore)")
            else:
                with db.transaction() as s:
                    esa.score_esa(s, cfg, model, mode=args.mode, log=_log)
    except (esa.DataUnavailable, ModelUnavailable) as e:
        _log(f"error: {e}")
        return 2
    _log(f"rows: {counts(db)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
