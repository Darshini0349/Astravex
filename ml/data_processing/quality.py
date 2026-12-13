"""Data-quality and physical-consistency checks for ESA CDM tables.

These checks verify the *meaning and units* of features numerically instead of trusting documentation:

* ``miss_distance``  ~= |relative_position_RTN|          (metres)
* ``relative_speed`` ~= |relative_velocity_RTN|          (m/s)
* ``x_position_covariance_det`` ~= det of the 3x3 position covariance rebuilt from sigmas + correlations
  (confirms the inferred unit m^6 and that sigmas are in metres)
* ``x_h_apo`` = a(1+e) - R_E and ``x_h_per`` = a(1-e) - R_E  -> implied Earth radius R_E (km)
* bounds: correlations in [-1, 1], sigmas > 0, risk <= 0, obs_used <= obs_available, risk <= max_risk_estimate

All functions are pure (DataFrame in, numbers out) so they are unit-testable on synthetic inputs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml.data_processing.schema import COLUMN_SPECS


def _rel_err_stats(reported: pd.Series, computed: pd.Series) -> dict:
    ok = reported.notna() & computed.notna() & (reported.abs() > 0)
    rel = ((computed[ok] - reported[ok]).abs() / reported[ok].abs()).to_numpy()
    if rel.size == 0:
        return {"n": 0}
    return {
        "n": int(rel.size),
        "median_rel_err": float(np.median(rel)),
        "p99_rel_err": float(np.quantile(rel, 0.99)),
        "max_rel_err": float(rel.max()),
        "frac_within_1pct": float((rel <= 0.01).mean()),
    }


def vector_norm_checks(df: pd.DataFrame) -> dict:
    pos = np.sqrt(df["relative_position_r"] ** 2 + df["relative_position_t"] ** 2 + df["relative_position_n"] ** 2)
    vel = np.sqrt(df["relative_velocity_r"] ** 2 + df["relative_velocity_t"] ** 2 + df["relative_velocity_n"] ** 2)
    return {
        "miss_distance_vs_norm_relative_position": _rel_err_stats(df["miss_distance"], pos),
        "relative_speed_vs_norm_relative_velocity": _rel_err_stats(df["relative_speed"], vel),
    }


def reconstruct_position_cov_det(df: pd.DataFrame, prefix: str) -> pd.Series:
    """det(C) for C = D R D with D = diag(sigma_r, sigma_t, sigma_n) and R the RTN position correlation matrix."""
    sr, st, sn = (df[f"{prefix}sigma_{a}"] for a in ("r", "t", "n"))
    rtr, rnr, rnt = df[f"{prefix}ct_r"], df[f"{prefix}cn_r"], df[f"{prefix}cn_t"]
    det_corr = 1 + 2 * rtr * rnr * rnt - rtr**2 - rnr**2 - rnt**2
    return (sr * st * sn) ** 2 * det_corr


def covariance_det_checks(df: pd.DataFrame) -> dict:
    out = {}
    for prefix, owner in (("t_", "target"), ("c_", "chaser")):
        rep = df[f"{prefix}position_covariance_det"]
        rec = reconstruct_position_cov_det(df, prefix)
        ok = (rep > 0) & (rec > 0)
        dlog = (np.log10(rec[ok]) - np.log10(rep[ok])).abs().to_numpy()
        out[owner] = {
            "n": int(ok.sum()),
            "n_nonpositive_reported": int((rep <= 0).sum()),
            "median_abs_log10_diff": float(np.median(dlog)) if dlog.size else None,
            "frac_within_0.01_dex": float((dlog <= 0.01).mean()) if dlog.size else None,
        }
    return out


def implied_earth_radius(df: pd.DataFrame) -> dict:
    out = {}
    for prefix, owner in (("t_", "target"), ("c_", "chaser")):
        a, e = df[f"{prefix}j2k_sma"], df[f"{prefix}j2k_ecc"]
        r_apo = a * (1 + e) - df[f"{prefix}h_apo"]
        r_per = a * (1 - e) - df[f"{prefix}h_per"]
        both = pd.concat([r_apo, r_per]).dropna()
        out[owner] = {
            "median_km": float(both.median()),
            "p01_km": float(both.quantile(0.01)),
            "p99_km": float(both.quantile(0.99)),
        }
    return out


CORR_ROUNDING_TOL = 1e-6  # |rho| may exceed 1 by float rounding when rho ~ +-1 (e.g. along-track vs radial-rate)
MAX_RISK_TOL_DEX = 0.01  # risk may exceed max_risk_estimate by the numerical tolerance of ESA's maximisation


def bound_checks(df: pd.DataFrame, risk_col: str = "risk") -> list[dict]:
    """Bound checks split into *real* violations (status PASS/FAIL) and rounding-level ones (status INFO)."""
    corr_cols = [c for c, s in COLUMN_SPECS.items() if s.group == "covariance" and s.unit == "-" and c in df]
    sigma_cols = [c for c, s in COLUMN_SPECS.items() if "_sigma_" in c and c in df]
    excess = df[corr_cols].abs() - 1
    rows = [
        ("|correlation| > 1 + 1e-6", int((excess > CORR_ROUNDING_TOL).sum().sum()), True),
        ("|correlation| in (1, 1 + 1e-6]  (float rounding)", int(((excess > 0) & (excess <= CORR_ROUNDING_TOL)).sum().sum()), False),
        ("sigma <= 0", int((df[sigma_cols] <= 0).sum().sum()), True),
        ("log10 Pc > 0", int((df[risk_col] > 0).sum()), True),
        ("time_to_tca < 0  (CDM issued after TCA)", int((df["time_to_tca"] < 0).sum()), False),
    ]
    if "max_risk_estimate" in df:
        d = df[risk_col] - df["max_risk_estimate"]
        rows.append((f"risk > max_risk_estimate + {MAX_RISK_TOL_DEX} dex", int((d > MAX_RISK_TOL_DEX).sum()), True))
        rows.append((f"risk > max_risk_estimate by <= {MAX_RISK_TOL_DEX} dex  (numerical tolerance)",
                     int(((d > 0) & (d <= MAX_RISK_TOL_DEX)).sum()), False))
    for p in ("t_", "c_"):
        rows.append((f"{p}obs_used > {p}obs_available", int((df[f"{p}obs_used"] > df[f"{p}obs_available"]).sum()), True))
    return [{"check": name, "count": n, "status": ("PASS" if n == 0 else "FAIL") if strict else "INFO"}
            for name, n, strict in rows]


def missing_value_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Missing-value counts per column (only columns with missing values), sorted descending."""
    n = len(df)
    miss = df.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    return pd.DataFrame({"missing": miss, "missing_frac": miss / n})


def missing_blocks(df: pd.DataFrame, min_frac: float = 0.0) -> list[dict]:
    """Group columns that are missing on exactly the same rows (reveals structural gaps, e.g. absent blocks)."""
    prof = missing_value_profile(df)
    prof = prof[prof["missing_frac"] > min_frac]
    blocks: dict[bytes, list[str]] = {}
    for col in prof.index:
        key = np.packbits(df[col].isna().to_numpy()).tobytes()
        blocks.setdefault(key, []).append(col)
    out = [{"columns": cols, "rows_missing": int(df[cols[0]].isna().sum())} for cols in blocks.values()]
    return sorted(out, key=lambda b: -b["rows_missing"])


def column_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column profile: group, owner, unit, missing fraction, number of unique values, range."""
    rows = []
    for col in df.columns:
        if col == "source_row":
            continue
        s = df[col]
        spec = COLUMN_SPECS.get(col)
        numeric = pd.api.types.is_numeric_dtype(s)
        rows.append({
            "column": col,
            "group": spec.group if spec else "label",
            "owner": spec.owner if spec else "event",
            "unit": (spec.unit + ("*" if spec.unit_source == "inferred" else "")) if spec else "log10(Pc)",
            "missing_frac": float(s.isna().mean()),
            "n_unique": int(s.nunique(dropna=True)),
            "min": float(s.min()) if numeric else None,
            "median": float(s.median()) if numeric else None,
            "max": float(s.max()) if numeric else None,
        })
    return pd.DataFrame(rows)
