"""Ingest ESA Kelvins CSV files into validated Parquet tables.

What this step does -- and deliberately does NOT do
---------------------------------------------------
* Reads each CSV with explicit dtypes and exact float round-tripping (no silent type inference / precision loss).
* Validates the 103-column schema and identifier integrity.
* Adds ``source_row`` (0-based row index in the original CSV) so every record stays traceable to the raw file.
* Writes ``data/processed/esa/<name>.parquet`` plus ``manifest.json`` (hashes, row/event counts, versions).
* Does NOT drop, impute, sort, filter or relabel anything. Cleaning decisions belong to Phase 2 and are documented.

Usage::

    python -m ml.data_processing.ingest            # all tables
    python -m ml.data_processing.ingest train test # selected tables
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ml.config import REPO_ROOT, DataConfig, load_config
from ml.data_processing.download import file_hash
from ml.data_processing.schema import PRIVATE_LABEL_COLUMN, pandas_dtypes, validate_columns
from ml.utils.logging import get_logger

log = get_logger(__name__)

TABLES = ("train", "test", "test_private", "raw_2015_2019")


def read_cdm_csv(path: Path, private_labels: bool = False) -> pd.DataFrame:
    """Read one CDM CSV with the documented schema. ``private_labels`` -> file uses ``true_risk`` not ``risk``."""
    # pandas >= 3 parses floats with round-trip precision by default (exactness is asserted in tests/test_ingest.py).
    df = pd.read_csv(path, dtype=pandas_dtypes(private_labels))
    validate_columns(df, private_labels)
    source_row = pd.Series(range(len(df)), name="source_row", dtype="int64", index=df.index)
    return pd.concat([source_row, df], axis=1)


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
        if out.returncode != 0:
            return None
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def ingest_table(cfg: DataConfig, name: str) -> dict:
    src = cfg.esa_file(name)
    if not src.exists():
        raise FileNotFoundError(f"{src} not found -- run `python -m ml.data_processing.download` first")
    private = name == "test_private"
    log.info("reading %s (%s)", name, src.name)
    df = read_cdm_csv(src, private_labels=private)

    out_dir = cfg.esa_processed_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}.parquet"
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, out, compression="zstd")
    log.info("wrote %s: %d rows, %d events", out.name, len(df), df["event_id"].nunique())

    return {
        "source_file": str(src.relative_to(cfg.esa_raw_dir)).replace("\\", "/"),
        "source_sha256": file_hash(src, "sha256"),
        "parquet": str(out.relative_to(REPO_ROOT)).replace("\\", "/"),
        "rows": int(len(df)),
        "events": int(df["event_id"].nunique()),
        "columns": int(df.shape[1] - 1),  # excluding added source_row
        "label_column": PRIVATE_LABEL_COLUMN if private else "risk",
    }


def ingest_all(names: tuple[str, ...] = TABLES, cfg: DataConfig | None = None) -> dict:
    cfg = cfg or load_config()
    manifest_path = cfg.esa_processed_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"tables": {}}
    for name in names:
        if name not in TABLES:
            raise ValueError(f"unknown table {name!r}; choose from {TABLES}")
        manifest["tables"][name] = ingest_table(cfg, name)
    manifest.update({
        "dataset": "ESA Kelvins Collision Avoidance Challenge",
        "doi": cfg.esa_kelvins.doi,
        "license": cfg.esa_kelvins.license,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_commit": _git_commit(),
        "versions": {"python": platform.python_version(), "pandas": pd.__version__, "pyarrow": pa.__version__},
    })
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("manifest written: %s", manifest_path)
    return manifest


def load_table(name: str, cfg: DataConfig | None = None) -> pd.DataFrame:
    """Load an ingested table (raises with a helpful message if ingestion has not been run)."""
    cfg = cfg or load_config()
    path = cfg.esa_processed_dir / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found -- run `python -m ml.data_processing.ingest` first")
    return pd.read_parquet(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tables", nargs="*", default=list(TABLES), help=f"subset of {TABLES}")
    args = parser.parse_args()
    manifest = ingest_all(tuple(args.tables))
    for name, info in manifest["tables"].items():
        print(f"{name:15s} rows={info['rows']:>7,d} events={info['events']:>6,d} -> {info['parquet']}")


if __name__ == "__main__":
    main()
