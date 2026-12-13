"""Load the ESA Kelvins events into the database and score them.

Scoring modes (stored per prediction, shown in the dashboard):

* ``out_of_fold``        eligible events, each scored by a package fitted on the other S2 (repeat 0) folds, i.e. a
                         model that never saw the event: the dashboard's numbers on ESA data are held-out numbers;
* ``deployed_unseen``    events with inputs but no valid label (excluded from training) scored by the deployed package;
* ``deployed_in_sample`` ``--mode deployed`` only: eligible events scored by the deployed package that was trained on
                         them (fast, but optimistic; labelled as such).
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sqlalchemy import delete, func, insert, select
from sqlalchemy.orm import Session

from backend.app.models import CDM, Event
from backend.app.services.model_service import ModelService, json_safe
from backend.app.services.store import CDM_FIELDS, register_version, store_predictions
from ml.config import DataConfig

ESA_SOURCES = ("esa_train", "esa_test")
RAW_FILE = "raw_2015_2019.parquet"
INSERT_CHUNK = 20_000
SCORE_CHUNK = 2_000


class DataUnavailable(RuntimeError):
    pass


def esa_key(key: int) -> str:
    return f"esa:{int(key)}"


def model_ready_tables(cfg: DataConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    D = cfg.model_ready_dir
    paths = [D / f for f in ("events.parquet", "splits.parquet", "features.parquet")]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise DataUnavailable(f"model-ready data missing ({missing[0]}): run the data pipeline first")
    return tuple(pd.read_parquet(p) for p in paths)  # type: ignore[return-value]


def raw_cdms(cfg: DataConfig, keys=None, columns=None) -> pd.DataFrame:
    """CDMs of the raw 2015-2019 dump (all CDMs, final ones included), in file order."""
    path = cfg.esa_processed_dir / RAW_FILE
    if not path.exists():
        raise DataUnavailable(f"{path} missing: run the ingestion step first")
    filters = [("event_id", "in", [int(k) for k in keys])] if keys is not None else None
    return pd.read_parquet(path, columns=columns, filters=filters)


def select_events(events: pd.DataFrame, limit: int | None, seed: int = 0) -> pd.Index:
    """All events, or ``limit`` of them: every eligible high-risk event first, then a random sample of the rest."""
    if not limit or limit >= len(events):
        return events.index
    hr = events.index[events["eligible"] & events["y_high_risk"]]
    if len(hr) >= limit:
        return hr[:limit].sort_values()
    rest = events.index.difference(hr).to_numpy()
    pick = np.random.default_rng(seed).choice(rest, size=limit - len(hr), replace=False)
    return hr.append(pd.Index(pick)).sort_values()


def _event_rows(ev: pd.DataFrame, n_cdms: pd.Series) -> list[dict]:
    rows = []
    for key, r in ev.iterrows():
        eligible = bool(r["eligible"])
        tca = r["tca_est"] if bool(r["date_accepted"]) and pd.notna(r["tca_est"]) else None
        rows.append({
            "event_key": esa_key(key), "source": f"esa_{r['source']}", "label": None,
            "source_event_id": int(r["source_event_id"]), "mission_id": int(r["mission_id"]),
            "chaser_group": int(r["chaser_group"]), "n_cdms": int(n_cdms.get(key, 0)),
            "n_input_cdms": int(r["n_input_cdms"]), "eligible": eligible,
            "final_time_to_tca": json_safe(r["final_ttca"]), "final_log10_pc": json_safe(r["y_log10_pc"]),
            "high_risk": bool(r["y_high_risk"]) if eligible else None,
            "latest_input_log10_pc": json_safe(r["latest_input_risk"]),
            "latest_input_time_to_tca": json_safe(r["latest_input_ttca"]),
            "chaser_object_type": None if pd.isna(r["final_object_type"]) else str(r["final_object_type"]),
            "tca_estimate": None if tca is None else pd.Timestamp(tca).round("s").to_pydatetime(),
        })
    return rows


def load_esa(session: Session, cfg: DataConfig, limit: int | None = None, replace: bool = False,
             log: Callable[[str], None] = print) -> dict:
    events, _, _ = model_ready_tables(cfg)
    existing = session.scalar(select(func.count()).select_from(Event).where(Event.source.in_(ESA_SOURCES)))
    if existing and not replace:
        log(f"{existing} ESA events already loaded (use --replace to reload)")
        return {"events": 0, "cdms": 0, "skipped": True}
    if existing:
        session.execute(delete(Event).where(Event.source.in_(ESA_SOURCES)))
        log(f"removed {existing} ESA events")

    keys = select_events(events, limit)
    ev = events.loc[keys]
    raw = raw_cdms(cfg, keys if limit else None, columns=["event_id", *CDM_FIELDS])
    raw = raw[raw["event_id"].isin(keys)]
    eid = raw["event_id"].to_numpy()
    is_final = np.r_[eid[1:] != eid[:-1], True]
    is_input = (raw["time_to_tca"].to_numpy() >= cfg.problem.cutoff_days) & ~is_final
    n_cdms = raw.groupby("event_id").size()

    ids = list(session.scalars(insert(Event).returning(Event.id, sort_by_parameter_order=True), _event_rows(ev, n_cdms)))
    key_to_id = dict(zip(ev.index.to_numpy().tolist(), ids))
    log(f"inserted {len(ids)} events")

    d = raw[list(CDM_FIELDS)].rename(columns=CDM_FIELDS)
    d = d.astype(object).where(d.notna(), None)
    d["event_id"] = raw["event_id"].map(key_to_id).to_numpy()
    d["seq"] = raw.groupby("event_id", sort=False).cumcount().to_numpy()
    d["is_input"], d["is_final"] = is_input, is_final
    rows = d.to_dict("records")
    for i in range(0, len(rows), INSERT_CHUNK):
        session.execute(insert(CDM), rows[i:i + INSERT_CHUNK])
    log(f"inserted {len(rows)} CDMs")
    return {"events": len(ids), "cdms": len(rows), "skipped": False}


def _score(session: Session, model: ModelService, pkg, X: pd.DataFrame, ids: list[int], mv, mode: str) -> int:
    for i in range(0, len(X), SCORE_CHUNK):
        part = X.iloc[i:i + SCORE_CHUNK]
        records, expl = model.score(part, pkg)
        store_predictions(session, ids[i:i + SCORE_CHUNK], records, expl, mv, [mode] * len(part))
    return len(X)


def score_esa(session: Session, cfg: DataConfig, model: ModelService, mode: str = "oof",
              log: Callable[[str], None] = print) -> dict:
    """Score every loaded ESA event that has input CDMs (see the module docstring for the modes)."""
    if mode not in ("oof", "deployed"):
        raise ValueError("mode must be 'oof' or 'deployed'")
    events, splits, X = model_ready_tables(cfg)
    loaded = session.execute(select(Event.event_key, Event.id).where(Event.source.in_(ESA_SOURCES))).all()
    if not loaded:
        raise DataUnavailable("no ESA events in the database: run `load-esa` first")
    key_to_id = {int(k.split(":", 1)[1]): i for k, i in loaded}
    scorable = X.index[X.index.isin(list(key_to_id))]
    eligible = events.index[events["eligible"]]
    pkg = model.package
    mv_dep = register_version(session, pkg.version, "deployed", pkg.describe(), activate=True)
    counts: dict[str, int] = {}

    if mode == "oof":
        from ml.baselines.run import load_baselines_config
        from ml.evaluation.protocol import iter_folds
        from ml.explainability.run import load_uncertainty_config
        from ml.serving.package import fit_package

        ucfg, bcfg = load_uncertainty_config(), load_baselines_config()
        thr = cfg.problem.high_risk_log10_threshold
        mv_oof = register_version(session, f"oof-s2r0-{pkg.version}", "out_of_fold",
                                  {"version": f"oof-s2r0-{pkg.version}", "scheme": "S2 repeat 0 (5 grouped folds)",
                                   "note": "each eligible event is scored by a package fitted without its fold; same "
                                           "configuration as the deployed package", "deployed_version": pkg.version},
                                  activate=True)
        y_reg, y_cls, groups = events["y_log10_pc"], events["y_high_risk"].astype(int), events["chaser_group"]
        for fold in iter_folds(events, splits, ["S2"], 1, cfg.splits.s4_test_years, cfg.splits.s4_embargo_days):
            test = fold.test[fold.test.isin(scorable)]
            if test.empty:
                continue
            fpkg = fit_package(X.loc[fold.train], y_reg.loc[fold.train].to_numpy(float),
                               y_cls.loc[fold.train].to_numpy(), groups.loc[fold.train].to_numpy(), ucfg,
                               bcfg["models"], thr, version=f"oof-s2r0-f{fold.fold}")
            n = _score(session, model, fpkg, X.loc[test], [key_to_id[k] for k in test], mv_oof, "out_of_fold")
            counts["out_of_fold"] = counts.get("out_of_fold", 0) + n
            log(f"fold {fold.fold}: scored {n} held-out events")
        rest = scorable[~scorable.isin(eligible)]
        counts["deployed_unseen"] = _score(session, model, pkg, X.loc[rest], [key_to_id[k] for k in rest], mv_dep,
                                           "deployed_unseen")
    else:
        for name, keys in (("deployed_in_sample", scorable[scorable.isin(eligible)]),
                           ("deployed_unseen", scorable[~scorable.isin(eligible)])):
            counts[name] = _score(session, model, pkg, X.loc[keys], [key_to_id[k] for k in keys], mv_dep, name)
    log(f"scored: {counts}")
    return counts


def example_cdms(cfg: DataConfig, key: int | None = None) -> tuple[int, pd.DataFrame, bool]:
    """All CDMs of one ESA event (a high-risk test-file event by default), and whether it is eligible."""
    events, _, _ = model_ready_tables(cfg)
    if key is None:
        cand = events.index[events["eligible"] & events["y_high_risk"] & (events["source"] == "test")]
        if cand.empty:
            raise DataUnavailable("no example event available")
        key = int(cand[0])
    if key not in events.index:
        raise KeyError(key)
    cdms = raw_cdms(cfg, [key]).drop(columns=["source_row"], errors="ignore")
    return key, cdms, bool(events.loc[key, "eligible"])
