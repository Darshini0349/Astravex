"""SGP4 propagation (Vallado et al. 2006 revision, via the ``sgp4`` package). Output: TEME frame, km and km/s.

SGP4 accuracy is of the order of 1 km at epoch and degrades by roughly 1-3 km per day away from it, so screening
results are indicative only (see ``orbital_engine/supplementary.py``).
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
from sgp4.api import SGP4_ERRORS, Satrec

from orbital_engine.propagation.tle import TLE

UNIX_EPOCH_JD = 2440587.5


class PropagationError(RuntimeError):
    pass


def to_datetime64(times) -> np.ndarray:
    """datetime / ISO string / datetime64 (scalar or sequence, UTC) -> datetime64[ns] array."""
    arr = np.atleast_1d(np.asarray(times))
    if arr.dtype == object:
        arr = np.array([np.datetime64(t.replace(tzinfo=None) if isinstance(t, datetime) else t, "ns") for t in arr])
    return arr.astype("datetime64[ns]")


def julian_date_split(times) -> tuple[np.ndarray, np.ndarray]:
    """(whole, fraction) Julian dates with the fraction kept separately for precision."""
    t = to_datetime64(times)
    days = (t - np.datetime64("1970-01-01T00:00:00", "ns")) / np.timedelta64(1, "D")
    jd = UNIX_EPOCH_JD + days
    whole = np.floor(jd - 0.5) + 0.5
    return whole, jd - whole


class Propagator:
    def __init__(self, tle: TLE):
        self.tle = tle
        self.sat = Satrec.twoline2rv(tle.line1, tle.line2)

    def state(self, times) -> tuple[np.ndarray, np.ndarray]:
        """Position [n, 3] (km) and velocity [n, 3] (km/s) in TEME at the given UTC times."""
        jd, fr = julian_date_split(times)
        err, r, v = self.sat.sgp4_array(jd, fr)
        if np.any(err):
            code = int(err[np.flatnonzero(err)[0]])
            raise PropagationError(f"{self.tle.label}: SGP4 error {code}: {SGP4_ERRORS.get(code, 'unknown')}")
        return np.asarray(r, float), np.asarray(v, float)

    def state_tsince(self, minutes: float) -> tuple[np.ndarray, np.ndarray]:
        """State at ``minutes`` after the TLE epoch (used by the verification tests)."""
        err, r, v = self.sat.sgp4_tsince(float(minutes))
        if err:
            raise PropagationError(f"{self.tle.label}: SGP4 error {err}: {SGP4_ERRORS.get(err, 'unknown')}")
        return np.asarray(r, float), np.asarray(v, float)
