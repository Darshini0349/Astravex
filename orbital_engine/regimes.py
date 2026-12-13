"""Orbit regime (LEO / MEO / GEO / HEO) and the orbit's size, from a TLE or from catalogue altitudes.

Rules, applied in order (altitudes above a spherical Earth of radius 6378.137 km):

* HEO  eccentricity >= 0.25 (highly elliptical: Molniya, Tundra, transfer orbits)
* GEO  period within 30 min of one sidereal day (1436 min) and eccentricity < 0.05 (geosynchronous belt)
* LEO  apogee altitude <= 2000 km
* MEO  everything else below the GEO belt (navigation constellations, ~20,000 km)
* "Beyond GEO" when even the perigee is above the GEO belt (graveyard orbits and higher)
"""
from __future__ import annotations

import math

from orbital_engine.propagation.tle import TLE

MU_KM3_S2 = 398600.4418
EARTH_RADIUS_KM = 6378.137
LEO_MAX_KM = 2000.0
GEO_ALT_KM = 35786.0
SIDEREAL_DAY_MIN = 1436.07

REGIMES = ("LEO", "MEO", "GEO", "HEO", "Beyond GEO")


def classify(perigee_km: float, apogee_km: float, period_min: float, eccentricity: float) -> str:
    if eccentricity >= 0.25:
        return "HEO"
    if abs(period_min - SIDEREAL_DAY_MIN) <= 30.0 and eccentricity < 0.05:
        return "GEO"
    if apogee_km <= LEO_MAX_KM:
        return "LEO"
    if perigee_km > GEO_ALT_KM + 500.0:
        return "Beyond GEO"
    return "MEO"


def _summary(perigee_km: float, apogee_km: float, period_min: float, inc_deg: float, ecc: float) -> dict:
    return {
        "regime": classify(perigee_km, apogee_km, period_min, ecc),
        "perigee_km": round(perigee_km, 1),
        "apogee_km": round(apogee_km, 1),
        "period_min": round(period_min, 2),
        "inclination_deg": round(inc_deg, 2),
        "eccentricity": round(ecc, 6),
    }


def orbit_from_tle(tle: TLE) -> dict:
    """Mean elements of line 2: inclination (cols 9-16), eccentricity (27-33), mean motion in rev/day (53-63)."""
    l2 = tle.line2
    inc = float(l2[8:16])
    ecc = float("0." + l2[26:33].strip())
    n_rev_day = float(l2[52:63])
    n_rad_s = n_rev_day * 2.0 * math.pi / 86400.0
    a = (MU_KM3_S2 / n_rad_s**2) ** (1.0 / 3.0)
    return _summary(a * (1 - ecc) - EARTH_RADIUS_KM, a * (1 + ecc) - EARTH_RADIUS_KM, 1440.0 / n_rev_day, inc, ecc)


def orbit_from_altitudes(perigee_km: float, apogee_km: float, period_min: float, inc_deg: float) -> dict:
    """Catalogue form (e.g. CelesTrak SATCAT): eccentricity follows from the two radii."""
    rp, ra = perigee_km + EARTH_RADIUS_KM, apogee_km + EARTH_RADIUS_KM
    return _summary(perigee_km, apogee_km, period_min, inc_deg, (ra - rp) / (ra + rp))
