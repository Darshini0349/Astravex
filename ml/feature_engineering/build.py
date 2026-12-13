"""Build the model-ready ESA dataset (Phase 2).

Outputs in ``data/model_ready/esa/``:

* ``events.parquet``     one row per event: identity, eligibility, targets, LRP inputs, inferred date, chaser group
* ``features.parquet``   event-level features (input CDMs only), indexed by ``event_key``
* ``sequences.parquet``  input CDMs in long format (``event_key``, ``step``) for sequence models (Phase 4)
* ``splits.parquet``     S1 official, S2 grouped CV (repeats), S3 leave-mission-out, S4 chronological years
* ``feature_dictionary.csv`` and ``manifest.json``

``event_key`` is the raw-dump ``event_id`` (unique across train and test; see ``linkage.py``).

Usage::

    python -m ml.feature_engineering.build
"""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ml.config import REPO_ROOT, DataConfig, load_config
from ml.data_processing.dating import SpaceWeatherHistory, date_events, download_space_weather
from ml.data_processing.events import input_mask, summarise_events
from ml.data_processing.ingest import _git_commit, load_table
from ml.data_processing.linkage import link_events
from ml.data_processing.splits import build_splits, chaser_groups
from ml.feature_engineering.event_features import build_event_features, describe_feature, feature_family
from ml.utils.logging import get_logger

log = get_logger(__name__)


class BuildConsistencyError(RuntimeError):
    pass


def _key_map(source_df: pd.DataFrame, raw: pd.DataFrame, name: str) -> pd.Series:
    mapping, diag = link_events(source_df, raw)
    if diag["left_unmatched"] or diag["left_ambiguous_fingerprints"]:
        raise BuildConsistencyError(f"{name}: {diag} -- every event must map uniquely to the raw dump")
    return mapping.set_index("left_event_id")["right_event_id"].rename("event_key")


def build_events(cfg: DataConfig, train, test, test_private, raw) -> tuple[pd.DataFrame, dict]:
    p = cfg.problem
    key_tr, key_te = _key_map(train, raw, "train"), _key_map(test, raw, "test")
    if set(key_tr) & set(key_te):
        raise BuildConsistencyError("an event appears in both the train and the test file")

    ev_tr = summarise_events(train, p).assign(source="train")
    ev_te = summarise_events(test, p, final_df=test_private, final_risk_col="true_risk").assign(source="test")
    ev_tr["event_key"] = key_tr.reindex(ev_tr.index)
    ev_te["event_key"] = key_te.reindex(ev_te.index)
    ev = pd.concat([ev_tr, ev_te]).rename_axis("source_event_id").reset_index().set_index("event_key").sort_index()

    events = pd.DataFrame({
        "source": ev["source"].astype("string"),
        "source_event_id": ev["source_event_id"].astype("int64"),
        "mission_id": ev["mission_id"].astype("int64"),
        "n_input_cdms": ev["n_input_cdms"].astype("int64"),
        "has_input": ev["has_input"],
        "eligible": ev["eligible"],
        "final_ttca": ev["final_ttca"],
        "final_object_type": ev["final_object_type"].astype("string"),
        "y_log10_pc": ev["final_risk"],
        "y_high_risk": ev["final_high_risk"],
        "y_at_floor": ev["final_at_floor"],
        "latest_input_risk": ev["latest_input_risk"],
        "latest_input_ttca": ev["last_input_ttca"],
    })

    # inferred dates (computed on the full raw sequences; metadata only, never a feature)
    hist = SpaceWeatherHistory.from_csv(download_space_weather(cfg), cfg.dating.window_start, cfg.dating.window_end)
    log.info("dating %d raw events from space-weather indices", raw["event_id"].nunique())
    dated = date_events(raw, hist, cfg.dating)
    events = events.join(dated[["tca_est", "tca_span_days", "dating_score", "date_accepted"]])

    first = raw.groupby("event_id", sort=False).head(1).set_index("event_id")
    events["chaser_group"] = chaser_groups(first[["mission_id", "c_j2k_sma", "c_j2k_inc", "c_j2k_ecc"]],
                                           cfg.splits.chaser_group_tolerance).reindex(events.index)
    return events, {"train": key_tr, "test": key_te}


def build_inputs(cfg: DataConfig, train, test, keys) -> pd.DataFrame:
    cut = cfg.problem.cutoff_days
    tr = train.loc[input_mask(train, cut)].assign(source="train")
    te = test.loc[input_mask(test, cut, contains_final=False)].assign(source="test")
    tr["event_key"] = tr["event_id"].map(keys["train"])
    te["event_key"] = te["event_id"].map(keys["test"])
    return pd.concat([tr, te], ignore_index=True)


def features_by_key(cfg: DataConfig, inputs: pd.DataFrame) -> pd.DataFrame:
    """Features indexed by event_key (computed per source file so file order is respected)."""
    parts = []
    for _, part in inputs.groupby("source", sort=False):
        f = build_event_features(part.drop(columns=["source", "event_key"]), cfg.problem, cfg.features)
        f.index = part.drop_duplicates("event_id").set_index("event_id").loc[f.index, "event_key"].to_numpy()
        parts.append(f)
    out = pd.concat(parts).sort_index()
    out.index.name = "event_key"
    return out


def cross_check_test_inputs(cfg: DataConfig, raw: pd.DataFrame, features: pd.DataFrame, events: pd.DataFrame) -> int:
    """Test-file features must equal features rebuilt from the raw dump for the same events (end-to-end check of
    linkage, cutoff and final-CDM exclusion). Returns the number of events compared."""
    test_keys = events.index[events["source"] == "test"]
    raw_te = raw[raw["event_id"].isin(test_keys)]
    raw_inputs = raw_te.loc[input_mask(raw_te, cfg.problem.cutoff_days)]
    rebuilt = build_event_features(raw_inputs, cfg.problem, cfg.features)
    a = features.loc[rebuilt.index, rebuilt.columns]
    close = np.isclose(a.to_numpy(), rebuilt.to_numpy(), rtol=1e-9, atol=1e-9, equal_nan=True)
    if not close.all():
        bad_cols = a.columns[~close.all(axis=0)].tolist()
        raise BuildConsistencyError(f"test-file features differ from raw-derived features in columns {bad_cols[:10]}")
    return len(rebuilt)


def build(cfg: DataConfig | None = None) -> dict:
    cfg = cfg or load_config()
    out_dir = cfg.model_ready_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    train, test, test_private, raw = (load_table(n, cfg) for n in ("train", "test", "test_private", "raw_2015_2019"))

    log.info("building event table (targets, dates, chaser groups)")
    events, keys = build_events(cfg, train, test, test_private, raw)
    log.info("building features from input CDMs only")
    inputs = build_inputs(cfg, train, test, keys)
    features = features_by_key(cfg, inputs)
    n_checked = cross_check_test_inputs(cfg, raw, features, events)
    log.info("cross-check passed: %d test events identical when rebuilt from the raw dump", n_checked)

    seq_cols = ["event_key", "source", "time_to_tca", "risk"] + [c for c in inputs.columns if c not in
                                                                 ("event_key", "source", "time_to_tca", "risk",
                                                                  "event_id", "mission_id", "source_row")]
    sequences = inputs[seq_cols].copy()
    sequences.insert(1, "step", inputs.groupby("event_key", sort=False).cumcount().astype("int64"))

    log.info("assigning splits S1-S4")
    splits = build_splits(events, cfg.splits)

    events.to_parquet(out_dir / "events.parquet")
    features.to_parquet(out_dir / "features.parquet")
    sequences.to_parquet(out_dir / "sequences.parquet", index=False)
    splits.to_parquet(out_dir / "splits.parquet")
    fdict = pd.DataFrame({"feature": features.columns,
                          "family": [feature_family(c) for c in features.columns],
                          "description": [describe_feature(c) for c in features.columns],
                          "missing_frac": features.isna().mean().round(4).to_numpy()})
    fdict.to_csv(out_dir / "feature_dictionary.csv", index=False)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_commit": _git_commit(),
        "config": json.loads(cfg.model_dump_json()),
        "counts": {"events": int(len(events)), "eligible": int(events["eligible"].sum()),
                   "eligible_high_risk": int((events["eligible"] & events["y_high_risk"]).sum()),
                   "features": int(features.shape[1]), "feature_rows": int(len(features)),
                   "sequence_rows": int(len(sequences)), "dated_events": int(events["date_accepted"].sum()),
                   "test_events_cross_checked": n_checked},
        "versions": {"python": platform.python_version(), "pandas": pd.__version__},
        "files": sorted(p.name for p in out_dir.iterdir() if p.suffix in (".parquet", ".csv")),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    log.info("wrote model-ready dataset to %s", out_dir.relative_to(REPO_ROOT))
    return manifest


def main() -> None:
    manifest = build()
    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
