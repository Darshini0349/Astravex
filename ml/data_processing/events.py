"""Event-level views of CDM time series.

Definitions (configurable in ``configs/data.yaml``; see research/methodology.md):

* **Event**: all CDMs sharing an ``event_id``. Rows of one event are contiguous and ordered by strictly
  decreasing ``time_to_tca`` (verified by :func:`check_event_structure`; never assumed).
* **Final CDM**: the last CDM of an event (= smallest ``time_to_tca``). It defines the regression target
  (final log10 Pc) and is **never** an input -- even if it was issued before the cutoff.
* **Input CDMs**: CDMs with ``time_to_tca >= cutoff_days`` (2 days), excluding the final CDM.
* **Eligible event** (competition test-set rule): >= 1 input CDM and final CDM with ``time_to_tca < 1`` day.
* **High risk**: final log10 Pc >= -6 (inclusive).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml.config import ProblemConfig


class EventStructureError(ValueError):
    """Raised when CDM rows are not grouped/ordered as the pipeline requires."""


def check_event_structure(df: pd.DataFrame) -> dict:
    """Verify contiguity of events and strictly decreasing ``time_to_tca`` within each event.

    Returns summary statistics; raises :class:`EventStructureError` on any violation, because every downstream
    step (final CDM, cutoff, sequence models) relies on this ordering.
    """
    eid = df["event_id"].to_numpy()
    ttca = df["time_to_tca"].to_numpy()
    if np.isnan(ttca).any():
        raise EventStructureError("time_to_tca contains missing values")
    boundaries = np.r_[True, eid[1:] != eid[:-1]]
    n_blocks = int(boundaries.sum())
    n_events = int(pd.unique(eid).size)
    if n_blocks != n_events:
        raise EventStructureError(f"events are not contiguous: {n_blocks} row blocks for {n_events} event ids")
    same_event_next = ~boundaries[1:]
    violations = int(((np.diff(ttca) >= 0) & same_event_next).sum())
    if violations:
        raise EventStructureError(f"{violations} consecutive CDM pairs are not strictly decreasing in time_to_tca")
    return {"rows": int(len(df)), "events": n_events, "contiguous": True, "strictly_decreasing_ttca": True}


def is_final_cdm(df: pd.DataFrame) -> pd.Series:
    """Boolean mask marking the last CDM of each event (assumes :func:`check_event_structure` passed)."""
    eid = df["event_id"].to_numpy()
    return pd.Series(np.r_[eid[1:] != eid[:-1], True], index=df.index, name="is_final_cdm")


def final_cdms(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[is_final_cdm(df)].set_index("event_id")


def input_mask(df: pd.DataFrame, cutoff_days: float, contains_final: bool = True) -> pd.Series:
    """Rows usable as model inputs: issued >= ``cutoff_days`` before TCA, never the final CDM.

    ``contains_final=False`` is for tables whose final CDMs were removed (competition test inputs).
    """
    mask = df["time_to_tca"] >= cutoff_days
    if contains_final:
        mask &= ~is_final_cdm(df)
    return mask.rename("is_input")


def summarise_events(
    df: pd.DataFrame,
    problem: ProblemConfig,
    final_df: pd.DataFrame | None = None,
    final_risk_col: str = "risk",
) -> pd.DataFrame:
    """One row per event with input/target bookkeeping used by reports, baselines and target generation.

    If ``final_df`` is given (e.g. ``test_private``), final CDMs come from it and every row of ``df`` is a
    candidate input; otherwise the last row of each event in ``df`` is the final CDM.
    """
    check_event_structure(df)
    contains_final = final_df is None
    inputs = df.loc[input_mask(df, problem.cutoff_days, contains_final=contains_final)]
    g_all = df.groupby("event_id", sort=False)
    g_in = inputs.groupby("event_id", sort=False)

    out = pd.DataFrame({
        "mission_id": g_all["mission_id"].first(),
        "n_cdms": g_all.size(),
        "first_ttca": g_all["time_to_tca"].first(),
    })
    out["n_input_cdms"] = g_in.size().reindex(out.index, fill_value=0).astype("int64")
    out["last_input_ttca"] = g_in["time_to_tca"].last()
    out["latest_input_risk"] = g_in["risk"].last()
    out["max_input_risk"] = g_in["risk"].max()

    if final_df is None:
        fin = final_cdms(df)
    else:
        fin = final_df.set_index("event_id")
        if not fin.index.is_unique:
            raise EventStructureError("final_df must contain exactly one CDM per event")
        missing = out.index.difference(fin.index)
        if len(missing):
            raise EventStructureError(f"{len(missing)} events have no final CDM in final_df")
        if final_risk_col not in fin.columns:
            raise EventStructureError(f"final_df has no column {final_risk_col!r}")
    out["final_ttca"] = fin["time_to_tca"].reindex(out.index)
    out["final_risk"] = fin[final_risk_col].reindex(out.index)
    out["final_object_type"] = fin["c_object_type"].reindex(out.index)
    if final_df is None:
        out["n_cdms_final_counted"] = out["n_cdms"]
    else:  # test inputs + 1 final CDM
        out["n_cdms_final_counted"] = out["n_cdms"] + 1

    thr, floor = problem.high_risk_log10_threshold, problem.risk_floor_log10
    out["has_input"] = out["n_input_cdms"] > 0
    out["final_within_window"] = out["final_ttca"] < problem.final_cdm_max_time_to_tca_days
    out["eligible"] = out["has_input"] & out["final_within_window"]
    out["final_high_risk"] = out["final_risk"] >= thr
    out["latest_input_high_risk"] = out["latest_input_risk"] >= thr  # NaN (no input) -> False
    out["final_at_floor"] = out["final_risk"] <= floor
    return out
