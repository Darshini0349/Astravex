"""Bridge model: AI risk for live close approaches.

A LightGBM model trained on ESA Kelvins history with only the features a live TLE screen can also compute
(ml/bridge/features.py). It is served from ml/saved_models/bridge (model.txt + summary.json with the isotonic
calibration). SHAP reasons come from LightGBM's own TreeSHAP (pred_contrib), turned into plain words.
If the package is missing, every score is None and the dashboard simply shows no AI column.
"""
from __future__ import annotations

import json
import math
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ml.bridge.features import FEATURES, MIN_TTCA_D, row

MODEL_DIR = Path(__file__).resolve().parents[3] / "ml/saved_models/bridge"
_lock = threading.Lock()
_state: dict = {}


def _load() -> dict | None:
    with _lock:
        if "ok" in _state:
            return _state if _state["ok"] else None
        try:
            import lightgbm as lgb

            summary = json.loads((MODEL_DIR / "summary.json").read_text())
            _state.update(ok=True, booster=lgb.Booster(model_file=str(MODEL_DIR / "model.txt")), summary=summary,
                          cx=np.asarray(summary["calibration"]["x"]), cy=np.asarray(summary["calibration"]["y"]))
        except Exception:  # noqa: BLE001 - no package: the AI column is simply absent
            _state["ok"] = False
            return None
        return _state


def reset() -> None:
    with _lock:
        _state.clear()


def model_version() -> str | None:
    s = _load()
    return s["summary"]["version"] if s else None


def summary() -> dict | None:
    s = _load()
    return {k: v for k, v in s["summary"].items() if k != "calibration"} if s else None


def _reasons(x: list[float], contrib: np.ndarray, clipped: bool) -> list[str]:
    words = {
        "log10_miss_m": lambda v: f"{'very close pass' if 10 ** v < 1001 else 'miss distance'} ({10 ** v - 1:,.0f} m)",
        "rel_speed_km_s": lambda v: f"fast encounter ({v:.1f} km/s)",
        "risk": lambda v: f"high physics Pc (1 in {10 ** -v:,.0f})" if v > -12 else "physics Pc",
        "time_to_tca_d": lambda v: f"soon ({v * 24:.0f} h away)",
        "t_alt_km": lambda v: f"busy altitude ({v:,.0f} km)",
        "c_alt_km": lambda v: f"other object's altitude ({v:,.0f} km)",
        "t_inc_deg": lambda v: f"orbit tilt ({v:.0f}°)",
        "c_inc_deg": lambda v: f"crossing orbit tilt ({v:.0f}°)",
        "t_ecc": lambda v: f"orbit shape (e = {v:.3f})",
        "c_ecc": lambda v: f"other orbit shape (e = {v:.3f})",
        "c_obs_age_d": lambda v: f"uncertain orbit (elements {v:.1f} days old)",
    }
    order = np.argsort(-contrib[: len(FEATURES)])
    out = []
    for i in order[:3]:
        if contrib[i] <= 0 or not math.isfinite(x[i]):
            break
        out.append(words[FEATURES[i]](x[i]))
    if not out:
        out.append("far apart and low physics Pc")
    if clipped:
        out.append("under 2 days away: scored as 2 days (the model's training rule)")
    return out


def score(x: list[float]) -> tuple[float, list[str]] | None:
    s = _load()
    if not s:
        return None
    clipped = math.isfinite(x[3]) and x[3] < MIN_TTCA_D
    xs = list(x)
    if clipped:
        xs[3] = MIN_TTCA_D
    arr = np.asarray([xs], dtype=float)
    raw = float(s["booster"].predict(arr)[0])
    p = float(np.interp(raw, s["cx"], s["cy"]))
    contrib = s["booster"].predict(arr, pred_contrib=True)[0]
    return round(p, 4), _reasons(xs, contrib, clipped)


def _ttca_days(tca: datetime) -> float:
    return (tca - datetime.now(timezone.utc)).total_seconds() / 86400.0


def _log10(pc: float | None) -> float:
    return math.log10(pc) if pc and pc > 0 else -30.0


def score_conjunction(c, pc: float | None) -> tuple[float, list[str]] | None:
    """A SOCRATES conjunction (LiveConjunction) with its estimated Pc."""
    if not _load():
        return None
    from backend.app.services import live_orbits

    orbits = live_orbits.catalogue_orbits({c.norad_id_1, c.norad_id_2})
    o1, o2 = orbits.get(c.norad_id_1) or {}, orbits.get(c.norad_id_2) or {}
    age = live_orbits.epoch_ages([c.norad_id_2]).get(c.norad_id_2)
    return score(row(c.min_range_km * 1000, c.relative_speed_km_s, _log10(pc), _ttca_days(c.tca_utc),
                     o1.get("apogee_km"), o1.get("perigee_km"), o2.get("apogee_km"), o2.get("perigee_km"),
                     o1.get("inclination_deg"), o2.get("inclination_deg"), o1.get("eccentricity"), o2.get("eccentricity"), age))


def score_approach(a: dict, primary: dict) -> tuple[float, list[str]] | None:
    """One approach from this project's SGP4 screen (other object = a, this object = primary)."""
    if not _load():
        return None
    from backend.app.services import live_orbits

    o1, o2 = primary.get("orbit") or {}, a.get("orbit") or {}
    age = live_orbits.epoch_ages([a["norad_id"]]).get(a["norad_id"])
    return score(row(a["miss_distance_km"] * 1000, a["relative_speed_km_s"], _log10(a.get("pc_assumed_covariance")),
                     _ttca_days(a["tca_utc"]), o1.get("apogee_km"), o1.get("perigee_km"), o2.get("apogee_km"),
                     o2.get("perigee_km"), o1.get("inclination_deg"), o2.get("inclination_deg"), o1.get("eccentricity"),
                     o2.get("eccentricity"), age))
