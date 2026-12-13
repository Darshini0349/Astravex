"""Validate CDMs submitted to the API and turn them into model features.

Features are computed by the same :func:`ml.feature_engineering.event_features.build_event_features` used for
training, from the CDMs issued at least ``cutoff_days`` before TCA (the planning horizon). Later CDMs are accepted but
ignored, so a caller can post a complete history. Missing fields become NaN, as in the ESA data; the model package's
out-of-distribution check flags events where too many features are missing.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ml.config import FeaturesConfig, ProblemConfig
from ml.data_processing.schema import COLUMN_SPECS, EXPECTED_COLUMNS
from ml.feature_engineering.event_features import OBJECT_TYPES, build_event_features

IDENTIFIERS = ("event_id", "mission_id")
NUMERIC_FIELDS: tuple[str, ...] = tuple(c for c in EXPECTED_COLUMNS if c not in (*IDENTIFIERS, "c_object_type"))
ACCEPTED_FIELDS = frozenset((*NUMERIC_FIELDS, "c_object_type", *IDENTIFIERS))
REQUIRED_FIELDS = ("time_to_tca", "risk")
MAX_TIME_TO_TCA_DAYS = 30.0


class CDMInputError(ValueError):
    """The submitted CDMs cannot be used (message is safe to show to the caller)."""


def _number(value, field: str, i: int) -> float:
    if value is None or (isinstance(value, str) and not value.strip()):
        return np.nan
    if isinstance(value, bool):
        raise CDMInputError(f"CDM {i}: '{field}' must be a number")
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise CDMInputError(f"CDM {i}: '{field}' must be a number, got {str(value)[:30]!r}") from None
    if not math.isfinite(x):
        raise CDMInputError(f"CDM {i}: '{field}' must be finite")
    return x


def cdm_frame(records: list[dict]) -> tuple[pd.DataFrame, list[str]]:
    """Schema-complete CDM table of one event, ordered by decreasing time to TCA, plus warnings."""
    unknown = sorted({k for r in records for k in r} - ACCEPTED_FIELDS)
    if unknown:
        raise CDMInputError(f"unknown CDM fields: {', '.join(unknown[:10])}"
                            + (f" (+{len(unknown) - 10} more)" if len(unknown) > 10 else ""))
    rows = []
    for i, rec in enumerate(records):
        for f in REQUIRED_FIELDS:
            if rec.get(f) is None:
                raise CDMInputError(f"CDM {i}: '{f}' is required")
        row = {f: _number(rec.get(f), f, i) for f in NUMERIC_FIELDS}
        t = rec.get("c_object_type")
        t = None if t is None or not str(t).strip() else str(t).strip().upper()
        if t is not None and t not in OBJECT_TYPES:
            raise CDMInputError(f"CDM {i}: c_object_type must be one of {', '.join(OBJECT_TYPES)}")
        row["c_object_type"] = t
        rows.append(row)
    df = pd.DataFrame(rows)

    if (df["risk"] > 0).any():
        raise CDMInputError("'risk' is log10(Pc) and must be <= 0")
    if (df["time_to_tca"] > MAX_TIME_TO_TCA_DAYS).any():
        raise CDMInputError(f"'time_to_tca' is in days and must be <= {MAX_TIME_TO_TCA_DAYS:g}")
    if df["time_to_tca"].duplicated().any():
        raise CDMInputError("two CDMs share the same time_to_tca; each CDM must have a distinct issue time")

    warnings = []
    ordered = df.sort_values("time_to_tca", ascending=False, kind="stable")
    if not ordered.index.equals(df.index):
        warnings.append("CDMs were re-ordered by decreasing time to TCA (order of issue).")
    df = ordered.reset_index(drop=True)
    df["event_id"], df["mission_id"] = 0, 0
    df = df[list(EXPECTED_COLUMNS)].astype({**{f: "float64" for f in NUMERIC_FIELDS}, "event_id": "int64",
                                            "mission_id": "int64", "c_object_type": "string"})
    absent = [f for f in NUMERIC_FIELDS if df[f].isna().all()]
    if absent:
        verb = "was" if len(absent) == 1 else "were"
        warnings.append(f"{len(absent)} of {len(NUMERIC_FIELDS)} CDM fields {verb} not provided ({', '.join(absent[:5])}"
                        f"{', …' if len(absent) > 5 else ''}) and treated as missing; predictions are most reliable "
                        "with complete CDMs.")
    return df, warnings


def event_features(cdms: pd.DataFrame, problem: ProblemConfig, fcfg: FeaturesConfig) -> tuple[pd.DataFrame, int, list[str]]:
    """Feature row of the event (index 0) from its input CDMs, the number of inputs used, and warnings."""
    inputs = cdms[cdms["time_to_tca"] >= problem.cutoff_days]
    if inputs.empty:
        raise CDMInputError(f"no CDM was issued at least {problem.cutoff_days:g} days before TCA; the model "
                            "forecasts from that planning horizon")
    warnings = []
    late = len(cdms) - len(inputs)
    if late:
        warnings.append(f"{late} CDM(s) issued less than {problem.cutoff_days:g} days before TCA were ignored "
                        "(the model forecasts from the planning horizon).")
    return build_event_features(inputs, problem, fcfg), len(inputs), warnings


def column_catalogue() -> list[dict]:
    """Accepted CDM fields with units and descriptions (for the Predict page and API docs)."""
    out = []
    for name in (*NUMERIC_FIELDS, "c_object_type"):
        spec = COLUMN_SPECS[name]
        out.append({"name": name, "unit": spec.unit, "group": spec.group, "owner": spec.owner,
                    "description": spec.description, "required": name in REQUIRED_FIELDS})
    return out
