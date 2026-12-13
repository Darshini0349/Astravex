"""Bridge-model features: only quantities that both an ESA CDM and a live TLE screen provide.

ESA CDM column            live screen source
miss_distance (m)         SGP4 / SOCRATES miss distance
relative_speed (m/s)      SGP4 / SOCRATES relative speed
risk (log10 Pc)           Pc with an assumed covariance (public TLEs carry none)
time_to_tca (days)        time until closest approach
t_h_apo / t_h_per (km)    object 1 apogee / perigee height (catalogue)
c_h_apo / c_h_per (km)    object 2 apogee / perigee height
t_j2k_inc, c_j2k_inc      inclinations (deg)
t_j2k_ecc, c_j2k_ecc      eccentricities
c_time_lastob_start (d)   age of object 2's elements (the closest live proxy for "time since last observation")
"""
from __future__ import annotations

import numpy as np

FEATURES = ["log10_miss_m", "rel_speed_km_s", "risk", "time_to_tca_d", "t_alt_km", "c_alt_km",
            "t_inc_deg", "c_inc_deg", "t_ecc", "c_ecc", "c_obs_age_d"]
RISK_FLOOR = -30.0
MIN_TTCA_D = 2.0  # the 2-day rule: training inputs are the latest CDM at least 2 days before closest approach


def row(miss_m, rel_speed_km_s, log10_pc, ttca_d, t_apo, t_per, c_apo, c_per, t_inc, c_inc, t_ecc, c_ecc, c_age_d):
    nan = float("nan")
    f = lambda x: nan if x is None else float(x)  # noqa: E731
    return [np.log10(max(f(miss_m), 0.0) + 1.0), f(rel_speed_km_s), max(f(log10_pc), RISK_FLOOR), f(ttca_d),
            (f(t_apo) + f(t_per)) / 2, (f(c_apo) + f(c_per)) / 2, f(t_inc), f(c_inc), f(t_ecc), f(c_ecc), f(c_age_d)]
