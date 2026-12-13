"""Per-event and global explanations of the tree models (TreeSHAP).

LightGBM computes exact (path-dependent) TreeSHAP natively with ``predict(..., pred_contrib=True)``; other tree
models use ``shap.TreeExplainer``. For the high-risk classifier, contributions explain the raw log-odds score
*before* calibration: isotonic calibration is monotone, so the direction of every contribution is preserved, but the
contributions do not add up to the calibrated probability.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMModel

from ml.baselines.models import LATEST_RISK, LRPScore, SklearnScore
from ml.feature_engineering.event_features import describe_feature, feature_family


def contributions(model, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """SHAP values ``[n, F]`` and the expected value ``[n]`` of a Phase 3 model's raw score."""
    if isinstance(model, LRPScore):  # the score IS the latest risk
        vals = np.zeros(X.shape)
        vals[:, X.columns.get_loc(LATEST_RISK)] = X[LATEST_RISK].to_numpy(float)
        return vals, np.zeros(len(X))
    est = model.estimator if isinstance(model, SklearnScore) else model
    if isinstance(est, LGBMModel):
        c = np.asarray(est.predict(X, pred_contrib=True), float)
        return c[:, :-1], c[:, -1]
    import shap

    explainer = shap.TreeExplainer(est)
    sv = explainer.shap_values(X)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv, float)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    ev = np.ravel(explainer.expected_value)
    return sv, np.full(len(X), float(ev[-1]))


def _num(v) -> float | None:
    v = float(v)
    return v if np.isfinite(v) else None


def top_contributions(values: np.ndarray, x: pd.Series, k: int = 8) -> list[dict]:
    """The ``k`` largest |contributions| of one event, with the feature value and a readable description."""
    order = np.argsort(-np.abs(values))[:k]
    names = list(x.index)
    return [{"feature": names[j], "value": _num(x.iloc[j]), "contribution": float(values[j]),
             "family": feature_family(names[j]), "description": describe_feature(names[j])} for j in order]


def global_importance(values: np.ndarray, names: list[str]) -> pd.DataFrame:
    imp = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(values).mean(axis=0)})
    imp["family"] = [feature_family(n) for n in names]
    imp["description"] = [describe_feature(n) for n in names]
    return imp.sort_values("mean_abs_shap", ascending=False, ignore_index=True)
