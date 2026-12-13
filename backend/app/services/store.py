"""Persistence helpers: model versions, predictions with explanations, user-submitted events."""
from __future__ import annotations

import uuid
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sqlalchemy import insert, select, update
from sqlalchemy.orm import Session

from backend.app.models import CDM, Event, Explanation, ModelVersion, Prediction, utcnow
from backend.app.services.model_service import PREDICTION_FIELDS, json_safe

CHUNK = 900  # stays below SQLite's bound-parameter limit in IN (...) clauses

CDM_FIELDS = {"time_to_tca": "time_to_tca", "risk": "log10_pc", "max_risk_estimate": "max_risk_estimate",
              "miss_distance": "miss_distance_m", "relative_speed": "relative_speed_m_s",
              "relative_position_r": "relative_position_r_m", "relative_position_t": "relative_position_t_m",
              "relative_position_n": "relative_position_n_m", "mahalanobis_distance": "mahalanobis_distance",
              "c_object_type": "chaser_object_type"}


def register_version(session: Session, version: str, kind: str, description: dict, activate: bool) -> ModelVersion:
    mv = session.scalar(select(ModelVersion).where(ModelVersion.version == version))
    if mv is None:
        mv = ModelVersion(version=version, kind=kind, description=json_safe(description), registered_at=utcnow())
        session.add(mv)
    else:
        mv.description = json_safe(description)
    if activate:
        session.execute(update(ModelVersion).where(ModelVersion.kind == kind, ModelVersion.version != version)
                        .values(is_active=False))
        mv.is_active = True
    session.flush()
    return mv


def store_predictions(session: Session, event_ids: Sequence[int], records: list[dict], explanations: list[dict],
                      mv: ModelVersion, modes: Sequence[str]) -> list[int]:
    """Insert predictions (marking earlier ones of the same events as no longer current) and their explanations."""
    ids = [int(e) for e in event_ids]
    if not (len(ids) == len(records) == len(explanations) == len(modes)):
        raise ValueError("event ids, records, explanations and modes must align")
    if not ids:
        return []
    for i in range(0, len(ids), CHUNK):
        session.execute(update(Prediction).where(Prediction.event_id.in_(ids[i:i + CHUNK]),
                                                 Prediction.is_current.is_(True)).values(is_current=False))
    now = utcnow()
    rows = [{"event_id": e, "model_version_id": mv.id, "scoring_mode": m, "is_current": True, "created_at": now,
             **{k: rec[k] for k in PREDICTION_FIELDS}} for e, m, rec in zip(ids, modes, records)]
    pred_ids = list(session.scalars(insert(Prediction).returning(Prediction.id, sort_by_parameter_order=True), rows))
    session.execute(insert(Explanation), [
        {"prediction_id": pid, "target": ex["target"], "base_value": ex["base_value"],
         "contributions": json_safe(ex["contributions"])} for pid, ex in zip(pred_ids, explanations)])
    return pred_ids


def cdm_rows(cdms: pd.DataFrame, event_id: int, is_input: np.ndarray, is_final: np.ndarray) -> list[dict]:
    """Key CDM columns of one or more events as insert rows (``cdms`` in order of issue)."""
    d = cdms[list(CDM_FIELDS)].rename(columns=CDM_FIELDS)
    d = d.astype(object).where(d.notna(), None)
    rows = d.to_dict("records")
    for k, r in enumerate(rows):
        r.update(event_id=event_id, seq=k, is_input=bool(is_input[k]), is_final=bool(is_final[k]))
    return rows


def store_user_event(session: Session, cdms: pd.DataFrame, label: str | None, cutoff_days: float,
                     latest_input: pd.Series) -> Event:
    """A user-submitted event with its CDMs (none is marked final: its outcome is unknown)."""
    is_input = (cdms["time_to_tca"] >= cutoff_days).to_numpy()
    ev = Event(event_key=f"user:{uuid.uuid4().hex[:16]}", source="user", label=label, n_cdms=len(cdms),
               n_input_cdms=int(is_input.sum()), eligible=False,
               latest_input_log10_pc=json_safe(latest_input.get("risk")),
               latest_input_time_to_tca=json_safe(latest_input.get("time_to_tca")),
               chaser_object_type=None if pd.isna(latest_input.get("c_object_type")) else str(latest_input["c_object_type"]),
               created_at=utcnow())
    session.add(ev)
    session.flush()
    session.execute(insert(CDM), cdm_rows(cdms, ev.id, is_input, np.zeros(len(cdms), bool)))
    return ev
