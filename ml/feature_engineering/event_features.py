"""Event-level features built ONLY from input CDMs (time_to_tca >= cutoff, final CDM excluded).

Leakage guarantee: :func:`build_event_features` receives the already-filtered input rows; it never sees CDMs
issued < 2 days before TCA or the final CDM. ``tests/test_features.py`` proves this by perturbing every
non-input row and checking the features do not change.

Feature families
----------------
* ``last_*``        snapshot of the most recent input CDM (all numeric columns, chaser type one-hot)
* ``hist_*``        aggregates of key series over the input history (mean/min/max/std/first/last/delta/slope)
* ``seq_*``         sequence bookkeeping (count, span, cadence)
* ``phys_*``        physics-motivated transforms of the latest CDM (dilution flag, max-risk gap, object size)
* ``miss_*``        missingness indicators for the structural missing blocks (dataset report section 8)

``mission_id`` is deliberately NOT a feature (it is a grouping key; using it would let a model memorise
satellites instead of learning physics). Inferred dates are never features.

Pandas note: "last CDM" values are selected by position (``groupby.tail(1)``), never with ``groupby().last()``,
because the latter skips NaN and would silently fill a missing value from an older CDM.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml.config import FeaturesConfig, ProblemConfig
from ml.data_processing.schema import EXPECTED_COLUMNS

OBJECT_TYPES: tuple[str, ...] = ("DEBRIS", "PAYLOAD", "ROCKET BODY", "UNKNOWN", "TBA")
# Raw covariance determinants reach 6.7e46 m^6 (placeholder covariances), beyond float32 used by tree libraries.
# They enter the model as log10 instead (hist_log10_{t,c}_cov_det_last), which carries the same information.
SNAPSHOT_AS_LOG_ONLY: tuple[str, ...] = ("t_position_covariance_det", "c_position_covariance_det")
NUMERIC_CDM_COLUMNS: tuple[str, ...] = tuple(
    c for c in EXPECTED_COLUMNS if c not in ("event_id", "mission_id", "c_object_type", *SNAPSHOT_AS_LOG_ONLY))


def _log10_pos(x: pd.Series) -> pd.Series:
    return np.log10(x.where(x > 0))


def history_series(inputs: pd.DataFrame) -> dict[str, pd.Series]:
    """Per-CDM series whose evolution over the input history is summarised (name -> values aligned to rows)."""
    return {
        "risk": inputs["risk"],
        "max_risk_estimate": inputs["max_risk_estimate"],
        "log10_max_risk_scaling": _log10_pos(inputs["max_risk_scaling"]),
        "log10_miss_distance": _log10_pos(inputs["miss_distance"]),
        "log10_mahalanobis": _log10_pos(inputs["mahalanobis_distance"]),
        "log10_c_cov_det": _log10_pos(inputs["c_position_covariance_det"]),
        "log10_t_cov_det": _log10_pos(inputs["t_position_covariance_det"]),
        "log10_c_sigma_t": _log10_pos(inputs["c_sigma_t"]),
        "c_obs_used": inputs["c_obs_used"],
    }


def _group_slope(key: pd.Series, t: pd.Series, y: pd.Series) -> pd.Series:
    """OLS slope of y on t per group (NaN when < 2 valid points or no spread in t)."""
    m = y.notna() & t.notna()
    d = pd.DataFrame({"k": key[m], "t": t[m], "y": y[m]})
    g = d.groupby("k", sort=False)
    dt = d["t"] - g["t"].transform("mean")
    dy = d["y"] - g["y"].transform("mean")
    num = (dt * dy).groupby(d["k"], sort=False).sum()
    den = (dt * dt).groupby(d["k"], sort=False).sum()
    return num / den.where(den > 0)


def build_event_features(inputs: pd.DataFrame, problem: ProblemConfig, fcfg: FeaturesConfig) -> pd.DataFrame:
    """One feature row per event that has >= 1 input CDM. ``inputs`` must be ordered as in the source file."""
    if inputs.empty:
        raise ValueError("no input CDMs given")
    if (inputs["time_to_tca"] < problem.cutoff_days).any():
        raise ValueError("inputs contain CDMs issued after the cutoff -- filter with events.input_mask first")
    key = inputs["event_id"]
    g = inputs.groupby("event_id", sort=False)
    last = g.tail(1).set_index("event_id")
    events = last.index

    feats: dict[str, pd.Series] = {}
    # --- snapshot of the latest input CDM
    for col in NUMERIC_CDM_COLUMNS:
        feats[f"last_{col}"] = last[col]
    for t in OBJECT_TYPES:
        is_t = (last["c_object_type"] == t).fillna(False)  # NA type -> 0 for every category
        feats[f"last_c_object_type_{t.lower().replace(' ', '_')}"] = is_t.astype("float64")

    # --- sequence bookkeeping
    n = g.size()
    first_ttca = g["time_to_tca"].first()  # time_to_tca has no NaN (enforced by check_event_structure)
    feats["seq_n_input_cdms"] = n.astype("float64")
    feats["seq_first_input_ttca"] = first_ttca
    feats["seq_input_span_days"] = first_ttca - last["time_to_tca"]
    feats["seq_mean_gap_days"] = feats["seq_input_span_days"] / (n - 1).where(n > 1)

    # --- history aggregates
    t = -inputs["time_to_tca"]  # increases towards TCA, in days
    pos_first = g.cumcount() == 0
    for name, s in history_series(inputs).items():
        gs = s.groupby(key, sort=False)
        first_v = s[pos_first.to_numpy()].set_axis(key[pos_first.to_numpy()].to_numpy())
        last_v = s.loc[g.tail(1).index].set_axis(events)
        feats[f"hist_{name}_last"] = last_v
        feats[f"hist_{name}_first"] = first_v
        feats[f"hist_{name}_mean"] = gs.mean()
        feats[f"hist_{name}_min"] = gs.min()
        feats[f"hist_{name}_max"] = gs.max()
        feats[f"hist_{name}_std"] = gs.std()  # ddof=1 -> NaN for a single CDM (no spread information)
        feats[f"hist_{name}_delta"] = last_v - first_v
        feats[f"hist_{name}_slope"] = _group_slope(key, t, s)

    risk = inputs["risk"]
    feats["hist_risk_frac_floor"] = (risk <= problem.risk_floor_log10).groupby(key, sort=False).mean()
    feats["hist_risk_frac_high"] = (risk >= problem.high_risk_log10_threshold).groupby(key, sort=False).mean()
    prev = g["risk"].shift(1)
    feats["hist_risk_delta_prev"] = (risk - prev).loc[g.tail(1).index].set_axis(events)

    # --- physics-motivated transforms of the latest CDM
    feats["phys_max_risk_gap"] = last["max_risk_estimate"] - last["risk"]
    feats["phys_combined_span_m"] = last["t_span"] + last["c_span"]
    feats["phys_diluted"] = (last["mahalanobis_distance"] < fcfg.diluted_mahalanobis_threshold).astype("float64")
    feats["phys_risk_at_floor"] = (last["risk"] <= problem.risk_floor_log10).astype("float64")
    feats["phys_risk_above_threshold"] = (last["risk"] >= problem.high_risk_log10_threshold).astype("float64")

    # --- missingness indicators (structural blocks)
    feats["miss_t_velocity_cov"] = last["t_sigma_rdot"].isna().astype("float64")
    feats["miss_c_velocity_cov"] = last["c_sigma_rdot"].isna().astype("float64")
    feats["miss_space_weather"] = last["F10"].isna().astype("float64")
    feats["miss_c_rcs"] = last["c_rcs_estimate"].isna().astype("float64")
    feats["miss_t_rcs"] = last["t_rcs_estimate"].isna().astype("float64")

    out = pd.DataFrame({k: v.reindex(events) for k, v in feats.items()}, index=events)
    out.index.name = "event_id"
    return out.astype("float64")


def feature_family(name: str) -> str:
    return name.split("_", 1)[0]


def describe_feature(name: str) -> str:
    """Human-readable description used in the generated feature dictionary."""
    if name.startswith("last_c_object_type_"):
        return f"latest input CDM: chaser object type is {name.removeprefix('last_c_object_type_').upper()} (0/1)"
    if name.startswith("last_"):
        return f"latest input CDM: `{name.removeprefix('last_')}`"
    if name.startswith("hist_"):
        series, agg = name.removeprefix("hist_").rsplit("_", 1)
        aggs = {"last": "latest value", "first": "first value", "mean": "mean", "min": "minimum", "max": "maximum",
                "std": "standard deviation (NaN for 1 CDM)", "delta": "latest minus first",
                "slope": "OLS slope per day towards TCA (NaN for < 2 CDMs)", "floor": "share of CDMs at the -30 floor",
                "high": "share of CDMs with log10 Pc >= -6", "prev": "latest minus previous CDM"}
        return f"input history of `{series}`: {aggs.get(agg, agg)}"
    return {
        "seq_n_input_cdms": "number of input CDMs (>= 2 days before TCA)",
        "seq_first_input_ttca": "time_to_tca of the first CDM [d]",
        "seq_input_span_days": "time between first and latest input CDM [d]",
        "seq_mean_gap_days": "mean time between consecutive input CDMs [d]",
        "phys_max_risk_gap": "max_risk_estimate minus risk (dex) of latest CDM",
        "phys_combined_span_m": "t_span + c_span of latest CDM [m] (object sizes used by the Pc algorithm)",
        "phys_diluted": "latest CDM in dilution regime: mahalanobis_distance below threshold (0/1)",
        "phys_risk_at_floor": "latest CDM risk at the -30 floor (0/1)",
        "phys_risk_above_threshold": "latest CDM risk >= high-risk threshold (0/1)",
        "miss_t_velocity_cov": "target velocity covariance missing in latest CDM (pre-2016 CDM format)",
        "miss_c_velocity_cov": "chaser velocity covariance missing in latest CDM",
        "miss_space_weather": "space-weather indices missing in latest CDM",
        "miss_c_rcs": "chaser RCS estimate missing in latest CDM",
        "miss_t_rcs": "target RCS estimate missing in latest CDM",
    }.get(name, name)
