"""Many satellites at once, for the dashboard's live globe (vectorised SGP4 via ``sgp4.api.SatrecArray``).

* ``SatelliteSet``     a whole TLE catalogue: Earth-fixed positions of every object on a time grid in one C++ call
* ``track``            one object's path over its next orbit, with altitude, inertial speed and sunlight
* ``screen_against``   closest approaches of one object to every other object of a set over the next hours
* ``sun_direction`` / ``sunlit``   low-precision Sun vector and a cylindrical Earth-shadow test

Frames follow ``orbital_engine/supplementary.py``: SGP4 output in TEME, rotated to Earth-fixed by GMST. As there,
everything is indicative (public TLEs, no covariance) and nothing here touches the ESA events or the ML model.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
from sgp4.api import Satrec, SatrecArray

from orbital_engine.conjunction.probability import max_pc_isotropic, pc_from_states
from orbital_engine.conjunction.screening import find_approaches
from orbital_engine.coordinate_frames.frames import ecef_to_geodetic, gmst82, teme_to_ecef
from orbital_engine.propagation.sgp4_propagator import Propagator, julian_date_split
from orbital_engine.propagation.tle import TLE
from orbital_engine.regimes import EARTH_RADIUS_KM, orbit_from_tle

DEFAULT_SIGMA_RTN_KM = (0.1, 0.3, 0.1)   # same assumed covariance as the pair screen (and CelesTrak SOCRATES)
DEFAULT_HARD_BODY_RADIUS_KM = 0.01
BAND_MARGIN_KM = 30.0       # mean-element perigee/apogee vs the osculating radius (J2 short-period terms ~10 km)
COARSE_MARGIN_KM = 10.0     # relative motion is nearly straight between grid points: the coarse miss errs < 1 km
CO_ORBIT_SPEED_KM_S = 0.05  # pairs this slow move together (docked, or flying in formation): not an encounter
MAX_REFINED = 2000          # encounters refined with SGP4 per screen, smallest coarse miss first (~2.5 ms each)
MAX_CHUNK_VALUES = 1_500_000  # floats per propagation chunk, to bound memory (~12 MB per array)
MAX_TRACK_SPAN_MIN = 1440.0


def _utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _times(start: datetime, seconds: np.ndarray) -> np.ndarray:
    t0 = np.datetime64(_utc(start).replace(tzinfo=None), "ns")
    return t0 + (np.asarray(seconds, float) * 1e9).astype("timedelta64[ns]")


# ------------------------------------------------------------------------------------------------ Sun and shadow


def sun_direction(jd) -> np.ndarray:
    """Unit vectors [n, 3] towards the Sun, mean equator and equinox of date (within ~0.01 deg of TEME).

    Low-precision solar coordinates of the Astronomical Almanac (accurate to 0.01 deg for 1950-2050)."""
    n = np.atleast_1d(np.asarray(jd, float)) - 2451545.0
    mean_lon = np.deg2rad(np.mod(280.460 + 0.9856474 * n, 360.0))
    anomaly = np.deg2rad(np.mod(357.528 + 0.9856003 * n, 360.0))
    lam = mean_lon + np.deg2rad(1.915 * np.sin(anomaly) + 0.020 * np.sin(2.0 * anomaly))
    eps = np.deg2rad(23.439 - 4.0e-7 * n)
    return np.stack([np.cos(lam), np.cos(eps) * np.sin(lam), np.sin(eps) * np.sin(lam)], axis=-1)


def shadow_margin_km(r_km, sun_dir) -> np.ndarray:
    """Signed distance [km] from the edge of Earth's shadow, modelled as a cylinder of Earth's radius behind Earth:
    positive in sunlight, negative in the shadow. It changes smoothly, so samples can be interpolated to find the
    moment an object enters or leaves the shadow."""
    r = np.atleast_2d(np.asarray(r_km, float))
    s = np.atleast_2d(np.asarray(sun_dir, float))
    along = np.sum(r * s, axis=-1)
    across = np.linalg.norm(r - along[:, None] * s, axis=-1)
    # on the day side, the distance from the Earth's centre; both forms agree on the terminator plane (along = 0)
    return np.where(along > 0.0, np.linalg.norm(r, axis=-1), across) - EARTH_RADIUS_KM


def sunlit(r_km, sun_dir) -> np.ndarray:
    """True where a position is outside Earth's shadow, modelled as a cylinder of Earth's radius behind Earth."""
    return shadow_margin_km(r_km, sun_dir) > 0.0


# ------------------------------------------------------------------------------------------------ a whole catalogue


class SatelliteSet:
    """A TLE catalogue propagated as one array (about 0.3 microseconds per object and time step)."""

    def __init__(self, tles: list[TLE]):
        self.tles, self.sats, self.orbits = [], [], []
        for t in tles:  # element sets SGP4 cannot use (e.g. a zero mean motion) are left out
            try:
                orbit, sat = orbit_from_tle(t), Satrec.twoline2rv(t.line1, t.line2)
            except (ValueError, ZeroDivisionError, OverflowError):
                continue
            self.tles.append(t)
            self.sats.append(sat)
            self.orbits.append(orbit)
        if not self.tles:
            raise ValueError("a satellite set needs at least one usable TLE")
        self._array = SatrecArray(self.sats)
        self.norad_ids = np.array([t.norad_id for t in self.tles], dtype=np.int64)
        self.epoch_s = np.array([t.epoch.timestamp() for t in self.tles])  # Unix seconds
        self.perigee_km = np.array([o["perigee_km"] for o in self.orbits])
        self.apogee_km = np.array([o["apogee_km"] for o in self.orbits])
        self.index = {int(n): i for i, n in enumerate(self.norad_ids)}

    def __len__(self) -> int:
        return len(self.tles)

    @property
    def median_epoch(self) -> datetime:
        return datetime.fromtimestamp(float(np.median(self.epoch_s)), timezone.utc)

    def positions_ecef(self, times) -> np.ndarray:
        """Earth-fixed positions [len(times), n, 3] in km; NaN where SGP4 fails (e.g. an object that has decayed)."""
        jd, fr = julian_date_split(times)
        err, r, _ = self._array.sgp4(jd, fr)  # r: [n, len(times), 3], TEME
        r = np.where((err != 0)[..., None], np.nan, r)
        theta = gmst82(jd + fr)[None, :]
        c, s = np.cos(theta), np.sin(theta)
        x, y = r[..., 0], r[..., 1]
        return np.stack([c * x + s * y, -s * x + c * y, r[..., 2]], axis=-1).transpose(1, 0, 2)


# ------------------------------------------------------------------------------------------------ one object


def track(tle: TLE, start: datetime, points: int = 181) -> dict:
    """The object's path from ``start`` over one orbit (at most a day), Earth-fixed, at evenly spaced times."""
    if points < 2:
        raise ValueError("a track needs at least two points")
    span_s = min(orbit_from_tle(tle)["period_min"], MAX_TRACK_SPAN_MIN) * 60.0
    secs = np.linspace(0.0, span_s, points)
    times = _times(start, secs)
    r, v = Propagator(tle).state(times)
    jd_w, jd_f = julian_date_split(times)
    jd = jd_w + jd_f
    r_ef, _ = teme_to_ecef(r, v, jd)
    lat, lon, alt = ecef_to_geodetic(r_ef)
    margin = shadow_margin_km(r, sun_direction(jd))
    return {
        "start_utc": _utc(start),
        "step_s": float(secs[1] - secs[0]),
        "ecef_km": np.round(r_ef, 3).tolist(),
        "lat_deg": np.round(lat, 4).tolist(),
        "lon_deg": np.round(lon, 4).tolist(),
        "alt_km": np.round(alt, 3).tolist(),
        "speed_km_s": np.round(np.linalg.norm(v, axis=1), 5).tolist(),  # inertial speed
        "sunlit": (margin > 0.0).tolist(),
        "shadow_km": np.round(margin, 3).tolist(),  # interpolate this, not "sunlit", to time the shadow's edge
    }


# ------------------------------------------------------------------------------------------------ catalogue screen


def _coarse_hits(sats: SatelliteSet, cand: np.ndarray, rp: np.ndarray, jd: np.ndarray, fr: np.ndarray,
                 step_s: float, threshold_km: float) -> list[tuple[int, int, float, float]]:
    """(candidate index, grid segment, straight-line miss [km], relative speed [km/s]) below the threshold."""
    arr = SatrecArray([sats.sats[i] for i in cand])
    chunk = max(2, MAX_CHUNK_VALUES // (3 * len(cand)))
    hits = []
    k0 = 0
    while k0 < len(jd) - 1:
        k1 = min(len(jd) - 1, k0 + chunk)
        err, r, _ = arr.sgp4(jd[k0:k1 + 1], fr[k0:k1 + 1])
        rel = r - rp[None, k0:k1 + 1, :]
        d0, dd = rel[:, :-1, :], np.diff(rel, axis=1)
        dd2 = np.einsum("ijk,ijk->ij", dd, dd)
        s = np.clip(-np.einsum("ijk,ijk->ij", d0, dd) / np.where(dd2 > 0.0, dd2, 1.0), 0.0, 1.0)
        miss = np.linalg.norm(d0 + s[..., None] * dd, axis=-1)
        miss[(err[:, :-1] != 0) | (err[:, 1:] != 0) | ~np.isfinite(miss)] = np.inf
        for c, k in zip(*np.nonzero(miss < threshold_km)):
            hits.append((int(cand[c]), k0 + int(k), float(miss[c, k]), float(np.sqrt(dd2[c, k])) / step_s))
        k0 = k1
    return hits


def _encounters(hits: list[tuple[int, int, float, float]]) -> list[tuple[int, int, float, float]]:
    """One entry per run of consecutive flagged segments of the same object: its segment with the smallest miss."""
    best: list[tuple[int, int, float, float]] = []
    last: dict[int, int] = {}
    for h in sorted(hits, key=lambda h: (h[0], h[1])):
        i, k = h[0], h[1]
        if last.get(i) == k - 1 and best and best[-1][0] == i:
            if h[2] < best[-1][2]:
                best[-1] = h
        else:
            best.append(h)
        last[i] = k
    return best


def screen_against(sats: SatelliteSet, primary: TLE, start: datetime, hours: float = 24.0, step_s: float = 60.0,
                   report_km: float = 25.0, max_results: int = 10, sigma_rtn_km=DEFAULT_SIGMA_RTN_KM,
                   hard_body_radius_km: float = DEFAULT_HARD_BODY_RADIUS_KM) -> dict:
    """Closest approaches of ``primary`` to every other object of ``sats`` in ``[start, start + hours]``.

    1. keep the objects whose perigee-apogee band overlaps the primary's (an encounter needs a common radius);
    2. propagate them all on a ``step_s`` grid and flag grid segments whose straight-line relative motion comes
       within ``report_km`` + 10 km (near an approach the relative motion is almost straight);
    3. refine each flagged encounter with SGP4 (Brent) and give it the same indicative Pc as the pair screen.
    Pairs moving together at under 50 m/s (docked or in formation) are listed separately, not as encounters."""
    if not 0 < hours <= 72:
        raise ValueError("hours must be in (0, 72]")
    if not 10 <= step_s <= 300:
        raise ValueError("step must be in [10, 300] s")
    start = _utc(start)
    n_steps = int(np.ceil(hours * 3600.0 / step_s - 1e-9)) + 1
    secs = np.arange(n_steps) * step_s
    times = _times(start, secs)
    jd, fr = julian_date_split(times)
    prim = Propagator(primary)
    rp, _ = prim.state(times)  # PropagationError when the primary itself cannot be propagated
    p_orbit = orbit_from_tle(primary)
    lo, hi = p_orbit["perigee_km"] - BAND_MARGIN_KM, p_orbit["apogee_km"] + BAND_MARGIN_KM
    cand = np.flatnonzero((sats.perigee_km - BAND_MARGIN_KM <= hi) & (sats.apogee_km + BAND_MARGIN_KM >= lo)
                          & (sats.norad_ids != primary.norad_id))

    hits = _coarse_hits(sats, cand, rp, jd, fr, step_s, report_km + COARSE_MARGIN_KM) if len(cand) else []
    together: dict[int, float] = {}
    to_refine = []
    for h in _encounters(hits):
        if h[3] < CO_ORBIT_SPEED_KM_S:
            together[h[0]] = min(h[2], together.get(h[0], np.inf))
        else:
            to_refine.append(h)
    to_refine.sort(key=lambda h: h[2])

    cov = np.diag(np.square(np.asarray(sigma_rtn_km, float)))
    t0 = times[0]
    results = []
    for i, k, _, _ in to_refine[:MAX_REFINED]:
        lo_s = max(0.0, (k - 1) * step_s)
        hi_s = min(float(secs[-1]), (k + 2) * step_s)
        other = Propagator(sats.tles[i])

        def state(p: Propagator, off: float = lo_s):
            return lambda s: p.state(t0 + ((off + np.asarray(s, float)) * 1e9).astype("timedelta64[ns]"))

        found = find_approaches(state(prim), state(other), hi_s - lo_s, step_s=10.0, max_results=1)
        if not found or found[0].miss_distance_km > report_km:
            continue
        a = found[0]
        if a.relative_speed_km_s < CO_ORBIT_SPEED_KM_S:
            together[i] = min(a.miss_distance_km, together.get(i, np.inf))
            continue
        try:
            pc = pc_from_states(a.r_a, a.v_a, cov, a.r_b, a.v_b, cov, hard_body_radius_km)
        except ValueError:
            pc = None
        results.append({
            "norad_id": int(sats.norad_ids[i]),
            "name": sats.tles[i].label,
            "orbit": sats.orbits[i],
            "tca_utc": start + timedelta(seconds=lo_s + a.t_s),
            "miss_distance_km": a.miss_distance_km,
            "relative_speed_km_s": a.relative_speed_km_s,
            "miss_rtn_km": [float(x) for x in a.miss_rtn_km],
            "pc_assumed_covariance": pc,
            "pc_max_isotropic": max_pc_isotropic(a.miss_distance_km, hard_body_radius_km),
        })
    results.sort(key=lambda r: r["miss_distance_km"])
    return {
        "primary": {"norad_id": primary.norad_id, "name": primary.label, "epoch_utc": primary.epoch,
                    "orbit": p_orbit},
        "start_utc": start,
        "duration_h": float(hours),
        "step_s": float(step_s),
        "catalogue_size": len(sats),
        "candidates": int(len(cand)),
        "report_km": float(report_km),
        "approaches": results[:max_results],
        "found": len(results),  # all approaches within report_km; "approaches" lists the closest max_results
        "complete": len(to_refine) <= MAX_REFINED,  # False: more encounters than were refined, so "found" is a floor
        "flying_together": [{"norad_id": int(sats.norad_ids[i]), "name": sats.tles[i].label,
                             "min_distance_km": float(d)}
                            for i, d in sorted(together.items(), key=lambda x: x[1])[:20]],
        "assumptions": {"sigma_rtn_km": list(map(float, sigma_rtn_km)), "hard_body_radius_km": hard_body_radius_km},
    }


__all__ = ["SatelliteSet", "track", "screen_against", "sun_direction", "sunlit"]
