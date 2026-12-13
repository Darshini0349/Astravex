"""Out-of-distribution (OOD) check: is an event's input inside the range the model was trained on?

A deliberately simple, explainable rule: for a few physically meaningful features, an event is flagged when a value
lies outside the training data's ``[q_low, q_high]`` quantile range, or when too many of its features are missing.
Each flag carries a human-readable reason, so an analyst can see *why* a prediction was sent to review.
Missing values in a checked feature are not flagged on their own (structural missing blocks are normal in CDMs).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class RangeOOD:
    def __init__(self, features: list[str], quantiles: tuple[float, float] = (0.001, 0.999),
                 max_missing_fraction: float = 0.6):
        self.features, self.quantiles, self.max_missing_fraction = list(features), tuple(quantiles), max_missing_fraction

    def fit(self, X: pd.DataFrame) -> "RangeOOD":
        missing = [f for f in self.features if f not in X.columns]
        if missing:
            raise KeyError(f"OOD features not in the feature table: {missing}")
        q = X[self.features].quantile(list(self.quantiles))
        self.low_ = q.iloc[0].to_dict()
        self.high_ = q.iloc[1].to_dict()
        return self

    def check(self, X: pd.DataFrame) -> tuple[np.ndarray, list[list[str]]]:
        """Returns (flag per row, list of reasons per row)."""
        reasons: list[list[str]] = [[] for _ in range(len(X))]
        for f in self.features:
            v = X[f].to_numpy(float) if f in X.columns else np.full(len(X), np.nan)
            lo, hi = self.low_[f], self.high_[f]
            for i in np.flatnonzero(np.isfinite(v) & ((v < lo) | (v > hi))):
                reasons[i].append(f"{f} = {v[i]:.4g} outside the training range [{lo:.4g}, {hi:.4g}]")
        frac = X.isna().mean(axis=1).to_numpy(float) if X.shape[1] else np.zeros(len(X))
        for i in np.flatnonzero(frac > self.max_missing_fraction):
            reasons[i].append(f"{100 * frac[i]:.0f}% of the features are missing")
        return np.array([bool(r) for r in reasons], dtype=bool), reasons
