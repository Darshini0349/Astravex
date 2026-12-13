"""Conformalised quantile regression (CQR) on the clipped log10 Pc scale, with grouped cross-fitting.

Romano, Patterson & Candès (2019), *Conformalized Quantile Regression*, NeurIPS:

1. fit lower / upper quantile regressors (alpha/2, 1 - alpha/2) and a median regressor;
2. conformity score on held-out data: ``E = max(q_lo(x) - y, y - q_hi(x))``;
3. ``Q`` = the ``ceil((n + 1)(1 - alpha))``-th smallest score; interval = ``[q_lo - Q, q_hi + Q]``.

Scores come from grouped K-fold out-of-fold predictions on the training data (folds keep chaser groups together and
are stratified on the high-risk label), then the quantile models are refitted on all training data. This
cross-conformal variant has a slightly weaker guarantee than a single split, so coverage is *measured* on held-out
folds by ``ml/explainability/run.py`` rather than assumed.

With ``target="delta"`` the models predict ``clip(y) - clip(latest input risk)``; the shift by the known latest risk
leaves conformity scores unchanged. Outputs are clipped to the support ``[clip, 0]`` (log10 Pc <= 0).

**Mondrian calibration.** About 80% of targets sit at the floor and are predicted almost exactly, so a single ``Q``
is ~0 and marginal coverage hides poor coverage where it matters. With ``mondrian_edges``, ``Q`` is computed
separately per bin of the *latest input risk* (known at prediction time): one floor bin, then bins between the
edges. Coverage then holds within each bin (Vovk et al., Mondrian conformal prediction). Risk bins with fewer than
``min_bin_size`` calibration events are pooled with their neighbours, in risk order, until each group is large enough
(an under-sized top group joins the one below): falling back to the global ``Q`` would give the highest-risk events
the floor-dominated ``Q`` of ~0. The grouping uses only calibration counts of the latest risk, never the labels.
Only the floor bin, or a non-floor total below ``min_bin_size``, falls back to the global ``Q``.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import StratifiedGroupKFold


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The ceil((n + 1)(1 - alpha))-th smallest score (+inf when n is too small for that rank)."""
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    return float(np.sort(scores)[k - 1]) if 0 < k <= n else float("inf")


class CQRegressor:
    def __init__(self, params: dict, alpha: float = 0.1, clip: float = -10.0, target: str = "delta",
                 n_folds: int = 5, seed: int = 0, threshold: float = -6.0,
                 mondrian_edges: list[float] | None = None, min_bin_size: int = 50):
        if target not in ("delta", "clip"):
            raise ValueError(f"unknown target {target!r}")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        self.params, self.alpha, self.clip, self.target = params, alpha, clip, target
        self.n_folds, self.seed, self.threshold = n_folds, seed, threshold
        self.mondrian_edges = sorted(mondrian_edges or [])
        self.min_bin_size = min_bin_size
        self.quantiles = (alpha / 2, 0.5, 1 - alpha / 2)

    def bins(self, latest: np.ndarray) -> np.ndarray:
        """Mondrian bin of each event: 0 = latest risk at/below the clip (floor), then 1 + #edges <= latest."""
        lc = np.maximum(np.asarray(latest, float), self.clip)
        if not self.mondrian_edges:
            return np.zeros(len(lc), dtype=int)
        return np.where(lc <= self.clip, 0, 1 + np.searchsorted(self.mondrian_edges, lc, side="right"))

    # ------------------------------------------------------------------ target transform
    def _anchor(self, latest: np.ndarray) -> np.ndarray:
        return np.maximum(np.asarray(latest, float), self.clip) if self.target == "delta" else np.zeros(len(latest))

    def _models(self) -> list[LGBMRegressor]:
        return [LGBMRegressor(objective="quantile", alpha=q, random_state=self.seed, **self.params)
                for q in self.quantiles]

    def _fit_models(self, X: pd.DataFrame, t: np.ndarray) -> list[LGBMRegressor]:
        return [m.fit(X, t) for m in self._models()]

    @staticmethod
    def _raw(models: list[LGBMRegressor], X: pd.DataFrame) -> np.ndarray:
        q = np.column_stack([m.predict(X) for m in models])
        return np.sort(q, axis=1)  # repair quantile crossing: lo <= median <= hi

    # ------------------------------------------------------------------ API
    def fit(self, X: pd.DataFrame, y: np.ndarray, latest: np.ndarray, groups: np.ndarray) -> "CQRegressor":
        y_c = np.maximum(np.asarray(y, float), self.clip)
        t = y_c - self._anchor(latest)
        strat = (np.asarray(y, float) >= self.threshold).astype(int)
        cv = StratifiedGroupKFold(n_splits=self.n_folds, shuffle=True, random_state=self.seed)
        oof = np.full((len(t), 3), np.nan)
        for itr, iva in cv.split(X, strat, groups=groups):
            oof[iva] = self._raw(self._fit_models(X.iloc[itr], t[itr]), X.iloc[iva])
        scores = np.maximum(oof[:, 0] - t, t - oof[:, 2])
        self.q_ = conformal_quantile(scores, self.alpha)
        b = self.bins(latest)
        self.bin_counts_ = {int(k): int(n) for k, n in zip(*np.unique(b, return_counts=True))}
        self.bin_groups_ = [[0]] + self._group_risk_bins(self.bin_counts_)
        self.q_bins_ = {}
        for group in self.bin_groups_:
            s = scores[np.isin(b, group)]
            q = conformal_quantile(s, self.alpha) if len(s) >= self.min_bin_size else self.q_
            self.q_bins_.update({k: q for k in group})
        q = self._q_for(b)
        self.oof_coverage_ = float(np.mean((oof[:, 0] - q <= t) & (t <= oof[:, 2] + q)))
        self.models_ = self._fit_models(X, t)
        return self

    def _group_risk_bins(self, counts: dict[int, int]) -> list[list[int]]:
        """Consecutive non-floor bins, each group closed once it holds ``min_bin_size`` calibration events."""
        groups, cur, n = [], [], 0
        for k in range(1, len(self.mondrian_edges) + 2):
            cur.append(k)
            n += counts.get(k, 0)
            if n >= self.min_bin_size:
                groups.append(cur)
                cur, n = [], 0
        if cur:
            if groups:
                groups[-1].extend(cur)
            else:
                groups.append(cur)
        return groups

    def _q_for(self, b: np.ndarray) -> np.ndarray:
        return np.array([self.q_bins_.get(int(k), self.q_) for k in b], dtype=float)

    def predict(self, X: pd.DataFrame, latest: np.ndarray) -> pd.DataFrame:
        raw = self._raw(self.models_, X) + self._anchor(latest)[:, None]
        q = self._q_for(self.bins(latest))
        lower = np.clip(raw[:, 0] - q, self.clip, 0.0)
        point = np.clip(raw[:, 1], self.clip, 0.0)
        upper = np.clip(raw[:, 2] + q, self.clip, 0.0)
        return pd.DataFrame({"point": point, "lower": np.minimum(lower, point), "upper": np.maximum(upper, point),
                             "q": q}, index=X.index)

    def explain_point(self, X: pd.DataFrame) -> np.ndarray:
        """TreeSHAP contributions of the median model ([n, F + 1], last column = expected value), in target units."""
        return self.models_[1].predict(X, pred_contrib=True)
