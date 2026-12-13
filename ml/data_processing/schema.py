"""Schema of the ESA Kelvins Collision Avoidance Challenge CDM tables (103 columns).

Sources
-------
* ``raw_data/raw_data_2015-2019.txt`` shipped inside Zenodo record 4463683 (official column description).
* https://kelvins.esa.int/collision-avoidance-challenge/data/

Conventions
-----------
* ``t_`` = *target* = the ESA-supported spacecraft; ``c_`` = *chaser* = the other object (debris, payload, ...).
* Relative quantities are expressed in the RTN frame (R = radial, T = transverse/along-track, N = normal/cross-track).
* ``unit_source`` records whether a unit is stated in the official documentation (``"doc"``) or was inferred by us
  from the values (``"inferred"``). Inferred units are checked numerically in ``quality.py`` and reported in
  ``research/dataset_report.md``; do not treat them as authoritative until that check passes.
* The documentation names orbit columns ``x_ecc``/``x_j2k_inc``/``x_j2k_sma``; the files actually contain
  ``x_j2k_ecc``/``x_j2k_inc``/``x_j2k_sma``. The file names are used here.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    group: str  # identifier | time | risk | geometry | space_weather | object | orbit | orbit_determination | covariance
    owner: str  # event | target | chaser
    unit: str
    unit_source: str  # doc | inferred | n/a
    description: str


# Exact column order observed in train_data.csv, test_data.csv and raw_data_2015-2019.gz (identical headers).
EXPECTED_COLUMNS: tuple[str, ...] = (
    "event_id", "time_to_tca", "mission_id", "risk", "max_risk_estimate", "max_risk_scaling",
    "miss_distance", "relative_speed", "relative_position_r", "relative_position_t", "relative_position_n",
    "relative_velocity_r", "relative_velocity_t", "relative_velocity_n",
    *(f"t_{s}" for s in (
        "time_lastob_start", "time_lastob_end", "recommended_od_span", "actual_od_span", "obs_available",
        "obs_used", "residuals_accepted", "weighted_rms", "rcs_estimate", "cd_area_over_mass",
        "cr_area_over_mass", "sedr", "j2k_sma", "j2k_ecc", "j2k_inc", "ct_r", "cn_r", "cn_t", "crdot_r",
        "crdot_t", "crdot_n", "ctdot_r", "ctdot_t", "ctdot_n", "ctdot_rdot", "cndot_r", "cndot_t", "cndot_n",
        "cndot_rdot", "cndot_tdot")),
    "c_object_type",
    *(f"c_{s}" for s in (
        "time_lastob_start", "time_lastob_end", "recommended_od_span", "actual_od_span", "obs_available",
        "obs_used", "residuals_accepted", "weighted_rms", "rcs_estimate", "cd_area_over_mass",
        "cr_area_over_mass", "sedr", "j2k_sma", "j2k_ecc", "j2k_inc", "ct_r", "cn_r", "cn_t", "crdot_r",
        "crdot_t", "crdot_n", "ctdot_r", "ctdot_t", "ctdot_n", "ctdot_rdot", "cndot_r", "cndot_t", "cndot_n",
        "cndot_rdot", "cndot_tdot")),
    "t_span", "c_span", "t_h_apo", "t_h_per", "c_h_apo", "c_h_per",
    "geocentric_latitude", "azimuth", "elevation", "mahalanobis_distance",
    "t_position_covariance_det", "c_position_covariance_det",
    "t_sigma_r", "c_sigma_r", "t_sigma_t", "c_sigma_t", "t_sigma_n", "c_sigma_n",
    "t_sigma_rdot", "c_sigma_rdot", "t_sigma_tdot", "c_sigma_tdot", "t_sigma_ndot", "c_sigma_ndot",
    "F10", "F3M", "SSN", "AP",
)

# test_data_private.csv holds the final CDM of each test event; its label column is named `true_risk`.
PRIVATE_LABEL_COLUMN = "true_risk"

CATEGORICAL_COLUMNS: tuple[str, ...] = ("c_object_type",)
INTEGER_ID_COLUMNS: tuple[str, ...] = ("event_id", "mission_id")

# --- Event-level (unique) columns: name -> (group, unit, unit_source, description) -----------------------------
_EVENT_COLUMNS: dict[str, tuple[str, str, str, str]] = {
    "event_id": ("identifier", "-", "n/a", "unique id per collision event (anonymised; ids differ between files)"),
    "mission_id": ("identifier", "-", "n/a", "identifier of the ESA-supported mission affected (anonymised)"),
    "time_to_tca": ("time", "day", "doc", "time interval between CDM creation and time of closest approach"),
    "risk": ("risk", "log10(Pc)", "doc", "self-computed collision probability at the epoch of each CDM (base-10 log)"),
    "max_risk_estimate": ("risk", "log10(Pc)", "inferred",
                          "maximum collision probability obtained by scaling the combined covariance"),
    "max_risk_scaling": ("risk", "-", "n/a", "covariance scaling factor used to compute max_risk_estimate"),
    "miss_distance": ("geometry", "m", "doc", "relative position magnitude between chaser and target at TCA"),
    "relative_speed": ("geometry", "m/s", "doc", "relative speed between chaser and target at TCA"),
    "relative_position_r": ("geometry", "m", "doc", "relative position at TCA, radial component"),
    "relative_position_t": ("geometry", "m", "doc", "relative position at TCA, transverse (along-track) component"),
    "relative_position_n": ("geometry", "m", "doc", "relative position at TCA, normal (cross-track) component"),
    "relative_velocity_r": ("geometry", "m/s", "doc", "relative velocity at TCA, radial component"),
    "relative_velocity_t": ("geometry", "m/s", "doc", "relative velocity at TCA, transverse component"),
    "relative_velocity_n": ("geometry", "m/s", "doc", "relative velocity at TCA, normal component"),
    "geocentric_latitude": ("geometry", "deg", "doc", "latitude of the conjunction point"),
    "azimuth": ("geometry", "deg", "doc", "relative velocity vector azimuth angle"),
    "elevation": ("geometry", "deg", "doc", "relative velocity vector elevation angle"),
    "mahalanobis_distance": ("geometry", "-", "n/a", "miss distance scaled with the combined uncertainty"),
    "c_object_type": ("object", "-", "n/a", "type of the chaser object (only non-numeric column)"),
    "F10": ("space_weather", "1e-22 W/(m2 Hz)", "doc", "10.7 cm radio flux index"),
    "F3M": ("space_weather", "1e-22 W/(m2 Hz)", "doc", "81-day running mean of F10.7"),
    "SSN": ("space_weather", "-", "n/a", "Wolf sunspot number"),
    "AP": ("space_weather", "-", "n/a", "daily planetary geomagnetic amplitude index"),
}

# --- Columns shared by target (t_) and chaser (c_): suffix -> (group, unit, unit_source, description) ---------
_SHARED_SUFFIXES: dict[str, tuple[str, str, str, str]] = {
    # covariance (RTN), standard deviations and correlation coefficients
    "sigma_r": ("covariance", "m", "doc", "radial position standard deviation"),
    "sigma_t": ("covariance", "m", "doc", "transverse (along-track) position standard deviation"),
    "sigma_n": ("covariance", "m", "doc", "normal (cross-track) position standard deviation"),
    "sigma_rdot": ("covariance", "m/s", "doc", "radial velocity standard deviation"),
    "sigma_tdot": ("covariance", "m/s", "doc", "transverse velocity standard deviation"),
    "sigma_ndot": ("covariance", "m/s", "doc", "normal velocity standard deviation"),
    "ct_r": ("covariance", "-", "n/a", "correlation: transverse position vs radial position"),
    "cn_r": ("covariance", "-", "n/a", "correlation: normal position vs radial position"),
    "cn_t": ("covariance", "-", "n/a", "correlation: normal position vs transverse position"),
    "crdot_r": ("covariance", "-", "n/a", "correlation: radial velocity vs radial position"),
    "crdot_t": ("covariance", "-", "n/a", "correlation: radial velocity vs transverse position"),
    "crdot_n": ("covariance", "-", "n/a", "correlation: radial velocity vs normal position"),
    "ctdot_r": ("covariance", "-", "n/a", "correlation: transverse velocity vs radial position"),
    "ctdot_t": ("covariance", "-", "n/a", "correlation: transverse velocity vs transverse position"),
    "ctdot_n": ("covariance", "-", "n/a", "correlation: transverse velocity vs normal position"),
    "ctdot_rdot": ("covariance", "-", "n/a", "correlation: transverse velocity vs radial velocity"),
    "cndot_r": ("covariance", "-", "n/a", "correlation: normal velocity vs radial position"),
    "cndot_t": ("covariance", "-", "n/a", "correlation: normal velocity vs transverse position"),
    "cndot_n": ("covariance", "-", "n/a", "correlation: normal velocity vs normal position"),
    "cndot_rdot": ("covariance", "-", "n/a", "correlation: normal velocity vs radial velocity"),
    "cndot_tdot": ("covariance", "-", "n/a", "correlation: normal velocity vs transverse velocity"),
    "position_covariance_det": ("covariance", "m^6", "inferred", "determinant of the 3x3 position covariance (~volume)"),
    # object properties
    "span": ("object", "m", "doc", "size used by the risk computation (minimum 2 m diameter assumed for the chaser)"),
    "rcs_estimate": ("object", "m2", "doc", "radar cross-section estimate"),
    "cd_area_over_mass": ("object", "m2/kg", "doc", "ballistic coefficient Cd*A/m"),
    "cr_area_over_mass": ("object", "m2/kg", "doc", "solar radiation pressure coefficient Cr*A/m"),
    # orbit
    "h_apo": ("orbit", "km", "doc", "apogee altitude (apogee radius minus Earth radius)"),
    "h_per": ("orbit", "km", "doc", "perigee altitude (perigee radius minus Earth radius)"),
    "j2k_ecc": ("orbit", "-", "n/a", "eccentricity (J2000)"),
    "j2k_inc": ("orbit", "deg", "doc", "inclination (J2000)"),
    "j2k_sma": ("orbit", "km", "doc", "semi-major axis (J2000)"),
    "sedr": ("orbit", "W/kg", "doc", "energy dissipation rate"),
    # orbit-determination (OD) quality
    "actual_od_span": ("orbit_determination", "day", "doc", "actual length of the OD update interval"),
    "recommended_od_span": ("orbit_determination", "day", "doc", "recommended length of the OD update interval"),
    "obs_available": ("orbit_determination", "count", "doc", "observations available for OD (per CDM)"),
    "obs_used": ("orbit_determination", "count", "doc", "observations used for OD (per CDM)"),
    "residuals_accepted": ("orbit_determination", "%", "inferred", "OD residuals accepted"),
    "weighted_rms": ("orbit_determination", "-", "n/a", "weighted RMS of the least-squares OD"),
    "time_lastob_start": ("orbit_determination", "day", "doc",
                          "start of interval (w.r.t. CDM creation) of the last accepted observation used in OD"),
    "time_lastob_end": ("orbit_determination", "day", "doc",
                        "end of interval (w.r.t. CDM creation) of the last accepted observation used in OD"),
}


def _build_specs() -> dict[str, ColumnSpec]:
    specs: dict[str, ColumnSpec] = {}
    for name, (group, unit, src, desc) in _EVENT_COLUMNS.items():
        owner = "chaser" if name == "c_object_type" else "event"
        specs[name] = ColumnSpec(name, group, owner, unit, src, desc)
    for prefix, owner in (("t_", "target"), ("c_", "chaser")):
        for suffix, (group, unit, src, desc) in _SHARED_SUFFIXES.items():
            name = prefix + suffix
            specs[name] = ColumnSpec(name, group, owner, unit, src, f"{owner}: {desc}")
    return specs


COLUMN_SPECS: dict[str, ColumnSpec] = _build_specs()


class SchemaError(ValueError):
    """Raised when a CDM table does not match the documented schema."""


def expected_columns(private_labels: bool = False) -> list[str]:
    cols = list(EXPECTED_COLUMNS)
    if private_labels:
        cols[cols.index("risk")] = PRIVATE_LABEL_COLUMN
    return cols


def pandas_dtypes(private_labels: bool = False) -> dict[str, str]:
    """Explicit dtypes used when reading CSVs (no silent type inference)."""
    dtypes: dict[str, str] = {}
    for col in expected_columns(private_labels):
        if col in INTEGER_ID_COLUMNS:
            dtypes[col] = "int64"
        elif col in CATEGORICAL_COLUMNS:
            dtypes[col] = "string"
        else:
            dtypes[col] = "float64"
    return dtypes


def validate_columns(df: pd.DataFrame, private_labels: bool = False) -> None:
    """Fail loudly if columns are missing/unexpected; order differences are tolerated but not silently ignored."""
    expected = expected_columns(private_labels)
    missing = [c for c in expected if c not in df.columns]
    unexpected = [c for c in df.columns if c not in expected]
    if missing or unexpected:
        raise SchemaError(f"schema mismatch: missing={missing} unexpected={unexpected}")
    for col in INTEGER_ID_COLUMNS:
        if df[col].isna().any():
            raise SchemaError(f"identifier column {col!r} contains missing values")
