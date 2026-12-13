"""Frame conversions for SGP4 output and conjunction geometry.

* **TEME -> Earth-fixed:** rotation about z by Greenwich mean sidereal time (IAU-82, Vallado eq. 3-47), i.e. the
  pseudo-Earth-fixed frame. Polar motion (tens of metres) and UT1-UTC (< 0.9 s) are neglected: adequate for display
  and screening, not for precise orbit determination.
* **Geodetic coordinates** on the WGS-84 ellipsoid (Bowring's iteration).
* **RTN** (radial, transverse, normal) basis of an orbit state, the frame of the ESA CDM relative-position columns.
"""
from __future__ import annotations

import numpy as np

OMEGA_EARTH = 7.292115146706979e-5  # rad/s
WGS84_A = 6378.137  # km
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


def gmst82(jd_ut1) -> np.ndarray:
    """Greenwich mean sidereal time [rad] for a Julian date (UT1 ~ UTC here)."""
    T = (np.asarray(jd_ut1, float) - 2451545.0) / 36525.0
    sec = 67310.54841 + (876600.0 * 3600.0 + 8640184.812866) * T + 0.093104 * T**2 - 6.2e-6 * T**3
    return np.mod(np.deg2rad(np.mod(sec, 86400.0) / 240.0), 2.0 * np.pi)


def _rot3(theta: np.ndarray, vec: np.ndarray) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    x, y, z = vec[..., 0], vec[..., 1], vec[..., 2]
    return np.stack([c * x + s * y, -s * x + c * y, z], axis=-1)


def teme_to_ecef(r_teme, v_teme, jd) -> tuple[np.ndarray, np.ndarray]:
    """Rotate TEME states [n, 3] into the Earth-fixed frame (km, km/s), accounting for Earth rotation in velocity."""
    r = np.atleast_2d(np.asarray(r_teme, float))
    v = np.atleast_2d(np.asarray(v_teme, float))
    theta = np.broadcast_to(gmst82(jd), (len(r),))
    r_ef = _rot3(theta, r)
    w = np.array([0.0, 0.0, OMEGA_EARTH])
    v_ef = _rot3(theta, v) - np.cross(w, r_ef)
    return r_ef, v_ef


def ecef_to_geodetic(r_ecef) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """WGS-84 latitude [deg], longitude [deg], altitude [km] of Earth-fixed positions [n, 3] (km)."""
    r = np.atleast_2d(np.asarray(r_ecef, float))
    x, y, z = r[:, 0], r[:, 1], r[:, 2]
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1.0 - WGS84_E2))
    for _ in range(6):
        n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * np.sin(lat) ** 2)
        lat = np.arctan2(z + WGS84_E2 * n * np.sin(lat), p)
    n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * np.sin(lat) ** 2)
    cos_lat = np.cos(lat)
    alt = np.where(np.abs(cos_lat) > 1e-10, p / np.where(np.abs(cos_lat) > 1e-10, cos_lat, 1.0) - n,
                   np.abs(z) - WGS84_A * np.sqrt(1.0 - WGS84_E2))
    return np.rad2deg(lat), np.rad2deg(lon), alt


def rtn_basis(r, v) -> np.ndarray:
    """Rows R, T, N (unit vectors) of the RTN frame of one state (r, v), as a 3x3 matrix."""
    r, v = np.asarray(r, float), np.asarray(v, float)
    R = r / np.linalg.norm(r)
    h = np.cross(r, v)
    N = h / np.linalg.norm(h)
    T = np.cross(N, R)
    return np.vstack([R, T, N])


def to_rtn(vec, r, v) -> np.ndarray:
    """Components of an inertial vector in the RTN frame of state (r, v)."""
    return rtn_basis(r, v) @ np.asarray(vec, float)
