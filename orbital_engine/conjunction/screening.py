"""Times of closest approach (TCA) between two objects.

1. sample the range ``|r_a - r_b|`` on a uniform grid (default 60 s);
2. refine every local minimum of the sampled range with a bounded scalar minimisation (Brent) of the propagated range
   between the neighbouring grid points;
3. report TCA, miss distance, relative speed and the miss vector in object A's RTN frame.

The state functions take seconds from the window start, so the search works with SGP4 or any other propagator
(the tests use straight-line motion with an analytic TCA).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

from orbital_engine.coordinate_frames.frames import to_rtn

StateFn = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]  # seconds [n] -> (r [n, 3], v [n, 3])


@dataclass
class Approach:
    t_s: float                    # seconds from the window start
    miss_distance_km: float
    relative_speed_km_s: float
    miss_rtn_km: np.ndarray       # miss vector (b - a) in A's RTN frame
    r_a: np.ndarray
    v_a: np.ndarray
    r_b: np.ndarray
    v_b: np.ndarray
    at_window_edge: bool = False  # the minimum sits on the window boundary: the true TCA may lie outside it


def _range(state_a: StateFn, state_b: StateFn, t: np.ndarray) -> np.ndarray:
    ra, _ = state_a(t)
    rb, _ = state_b(t)
    return np.linalg.norm(rb - ra, axis=1)


def find_approaches(state_a: StateFn, state_b: StateFn, duration_s: float, step_s: float = 60.0,
                    max_results: int = 5) -> list[Approach]:
    """Local range minima in ``[0, duration_s]``, closest first."""
    if duration_s <= 0 or step_s <= 0:
        raise ValueError("duration and step must be positive")
    t = np.linspace(0.0, duration_s, max(int(np.ceil(duration_s / step_s - 1e-9)), 1) + 1)
    d = _range(state_a, state_b, t)
    idx = [k for k in range(len(t)) if (k == 0 or d[k] <= d[k - 1]) and (k == len(t) - 1 or d[k] <= d[k + 1])]
    out = []
    for k in idx:
        lo, hi = t[max(k - 1, 0)], t[min(k + 1, len(t) - 1)]
        if hi > lo:
            res = minimize_scalar(lambda s: float(_range(state_a, state_b, np.array([s]))[0]), bounds=(lo, hi),
                                  method="bounded", options={"xatol": 1e-3})
            ts = float(res.x)
        else:
            ts = float(t[k])
        if any(abs(ts - a.t_s) < 1.0 for a in out):  # a flat stretch of the grid can yield the same minimum twice
            continue
        ra, va = (a[0] for a in state_a(np.array([ts])))
        rb, vb = (a[0] for a in state_b(np.array([ts])))
        out.append(Approach(ts, float(np.linalg.norm(rb - ra)), float(np.linalg.norm(vb - va)),
                            to_rtn(rb - ra, ra, va), ra, va, rb, vb,
                            at_window_edge=min(ts, duration_s - ts) < 1e-2))
    out.sort(key=lambda a: a.miss_distance_km)
    return out[:max_results]
