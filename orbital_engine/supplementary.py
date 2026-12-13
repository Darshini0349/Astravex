"""Screen a pair of NORAD-identified objects from public TLEs (supplementary analysis for the orbit view).

The Pc reported here uses an **assumed** covariance (default RTN sigmas 0.1 / 0.3 / 0.1 km per object, the shape
CelesTrak SOCRATES assumes) and an **assumed** hard-body radius. It illustrates the encounter geometry; it is not an
operational Pc, and it is never compared with or mixed into the ESA ``risk`` labels.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np

from orbital_engine.conjunction.probability import max_pc_isotropic, pc_from_states
from orbital_engine.conjunction.screening import find_approaches
from orbital_engine.coordinate_frames.frames import ecef_to_geodetic, teme_to_ecef
from orbital_engine.propagation.sgp4_propagator import Propagator, julian_date_split
from orbital_engine.propagation.tle import TLE
from orbital_engine.regimes import orbit_from_tle

DEFAULT_SIGMA_RTN_KM = (0.1, 0.3, 0.1)
DEFAULT_HARD_BODY_RADIUS_KM = 0.01
MAX_TRACK_POINTS = 1500
LOW_RELATIVE_SPEED_KM_S = 0.1
DISCLAIMER = ("Supplementary TLE/SGP4 analysis with an assumed covariance and hard-body radius: indicative geometry "
              "only, not an operational collision probability and not comparable with ESA CDM risk values.")


def _utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def screen_pair(tle_a: TLE, tle_b: TLE, start: datetime, duration_h: float = 24.0, step_s: float = 60.0,
                sigma_rtn_km=DEFAULT_SIGMA_RTN_KM, hard_body_radius_km: float = DEFAULT_HARD_BODY_RADIUS_KM,
                track_step_s: float = 60.0, max_results: int = 3) -> dict:
    if not 0 < duration_h <= 24 * 7:
        raise ValueError("duration must be in (0, 168] hours")
    if (tle_a.line1, tle_a.line2) == (tle_b.line1, tle_b.line2):
        raise ValueError("the two TLEs are identical")
    start = _utc(start)
    t0 = np.datetime64(start.replace(tzinfo=None), "ns")
    props = [Propagator(tle_a), Propagator(tle_b)]

    def state_fn(p: Propagator):
        return lambda sec: p.state(t0 + (np.asarray(sec, float) * 1e9).astype("timedelta64[ns]"))

    approaches = find_approaches(state_fn(props[0]), state_fn(props[1]), duration_h * 3600.0, step_s, max_results)
    cov = np.diag(np.square(np.asarray(sigma_rtn_km, float)))
    results = []
    for a in approaches:
        tca = start + timedelta(seconds=a.t_s)
        try:
            pc = pc_from_states(a.r_a, a.v_a, cov, a.r_b, a.v_b, cov, hard_body_radius_km)
        except ValueError:
            pc = None
        jd_w, jd_f = julian_date_split(t0 + np.timedelta64(int(round(a.t_s * 1e9)), "ns"))
        ef = [teme_to_ecef(r, v, jd_w + jd_f)[0][0] for r, v in ((a.r_a, a.v_a), (a.r_b, a.v_b))]
        results.append({
            "tca_utc": tca.isoformat(timespec="milliseconds"),
            "miss_distance_km": a.miss_distance_km,
            "relative_speed_km_s": a.relative_speed_km_s,
            "miss_rtn_km": [float(x) for x in a.miss_rtn_km],
            "pc_assumed_covariance": pc,
            "pc_max_isotropic": max_pc_isotropic(a.miss_distance_km, hard_body_radius_km),
            "at_window_edge": a.at_window_edge,
            "ecef_a_km": [round(float(x), 4) for x in ef[0]],
            "ecef_b_km": [round(float(x), 4) for x in ef[1]],
            # inertial (TEME) states at TCA, for the encounter animation; mm / mm/s resolution
            "teme_a": {"r_km": [round(float(x), 6) for x in a.r_a], "v_km_s": [round(float(x), 9) for x in a.v_a]},
            "teme_b": {"r_km": [round(float(x), 6) for x in a.r_b], "v_km_s": [round(float(x), 9) for x in a.v_b]},
        })

    span = duration_h * 3600.0
    step = max(track_step_s, span / MAX_TRACK_POINTS)
    secs = np.linspace(0.0, span, int(np.ceil(span / step - 1e-9)) + 1)
    times = t0 + (secs * 1e9).astype("timedelta64[ns]")
    jd_whole, jd_frac = julian_date_split(times)
    tracks = []
    for p in props:
        r, v = p.state(times)
        r_ef, _ = teme_to_ecef(r, v, jd_whole + jd_frac)
        lat, lon, alt = ecef_to_geodetic(r_ef)
        tracks.append({"ecef_km": np.round(r_ef, 3).tolist(), "lat_deg": np.round(lat, 4).tolist(),
                       "lon_deg": np.round(lon, 4).tolist(), "alt_km": np.round(alt, 3).tolist()})

    warnings = []
    for tle in (tle_a, tle_b):
        age = abs((start - tle.epoch).total_seconds()) / 86400.0
        if age > 7:
            warnings.append(f"{tle.label}: window starts {age:.0f} days from the TLE epoch; SGP4 errors grow by "
                            "~1-3 km per day, so the geometry is unreliable.")
    if any(r["relative_speed_km_s"] < LOW_RELATIVE_SPEED_KM_S for r in results):
        warnings.append(f"Relative speed below {LOW_RELATIVE_SPEED_KM_S * 1000:.0f} m/s at an approach: the "
                        "short-encounter (straight-line) model behind the 2-D Pc is a poor approximation there.")
    if any(r["at_window_edge"] for r in results):
        warnings.append("A closest approach lies on the window boundary; the true TCA may be outside the window.")
    return {
        "objects": [{"norad_id": t.norad_id, "name": t.label, "epoch_utc": t.epoch.isoformat(timespec="seconds"),
                     "orbit": orbit_from_tle(t)} for t in (tle_a, tle_b)],
        "window": {"start_utc": start.isoformat(timespec="seconds"), "duration_h": duration_h, "step_s": step_s},
        "approaches": results,
        "tracks": {"times_utc": [str(t)[:23] + "Z" for t in times], "objects": tracks},
        "assumptions": {"sigma_rtn_km": list(map(float, sigma_rtn_km)), "hard_body_radius_km": hard_body_radius_km,
                        "frame": "TEME -> Earth-fixed via GMST (polar motion neglected)"},
        "warnings": warnings,
        "disclaimer": DISCLAIMER,
    }
