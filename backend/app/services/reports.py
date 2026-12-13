"""Evaluation results (Phases 3-5) from ``data/experiments`` for the Models page.

Only pooled tables are served (a few hundred rows); per-event prediction files stay on disk.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

from backend.app.services.model_service import json_safe

TABLES = {
    "phase3": {"metrics": "metrics.parquet", "paired": "paired_vs_lrp.parquet"},
    "phase4": {"metrics": "metrics.parquet", "paired": "paired.parquet"},
    "phase5": {"metrics": "metrics.parquet", "policy": "policy.parquet", "importance": "importance.parquet"},
}
TOP_FEATURES = 20


@lru_cache(maxsize=32)
def _read(path: str, mtime: float) -> list[dict]:
    df = pd.read_parquet(path)
    if Path(path).name == "importance.parquet":  # one fold's global TreeSHAP importance: keep the top features
        df = (df.sort_values("mean_abs_shap", ascending=False).groupby("target", sort=False).head(TOP_FEATURES)
              .drop(columns=[c for c in ("split", "fold") if c in df.columns]))
    return json_safe(df.to_dict("records"))


def experiment_tables(root: Path) -> dict:
    out: dict[str, dict] = {}
    for phase, files in TABLES.items():
        tables = {}
        for name, fname in files.items():
            p = Path(root) / phase / fname
            if p.is_file():
                tables[name] = _read(str(p), p.stat().st_mtime)
        if tables:
            out[phase] = tables
    return out
