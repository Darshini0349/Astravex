"""Evaluation metrics for SW-5 (classification, regression, competition loss, paired cluster bootstrap).

Conventions: ``y`` is the final log10 Pc; the high-risk class is ``y >= threshold`` (default -6, inclusive).
The ESA competition loss is L = MSE_HR / F2 with low-risk predictions clipped to -6.001 (Uriot et al. 2021);
our implementation reproduces the published LRP score of 0.694 on the official test set (tests/test_metrics.py).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b else float("nan")


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true, y_pred = np.asarray(y_true, bool), np.asarray(y_pred, bool)
    return {"tp": int((y_true & y_pred).sum()), "fp": int((~y_true & y_pred).sum()),
            "fn": int((y_true & ~y_pred).sum()), "tn": int((~y_true & ~y_pred).sum())}


def fbeta_from_confusion(c: dict, beta: float) -> float:
    p = _safe_div(c["tp"], c["tp"] + c["fp"])
    r = _safe_div(c["tp"], c["tp"] + c["fn"])
    if not (p > 0 and r > 0):  # nan or zero precision/recall -> F = 0 (no correct positive predictions)
        return 0.0
    return (1 + beta**2) * p * r / (beta**2 * p + r)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray | None = None,
                           score: np.ndarray | None = None) -> dict:
    """Hard-label metrics, plus probabilistic ones when ``proba`` (calibrated) or a ranking ``score`` is given.

    ``score`` is any monotone risk score (e.g. LRP's latest risk) -- used only for ranking metrics (PR-AUC,
    ROC-AUC). Brier score is computed only from ``proba``, which must be a calibrated probability.
    """
    c = confusion(y_true, y_pred)
    out = {**c,
           "precision": _safe_div(c["tp"], c["tp"] + c["fp"]),
           "recall": _safe_div(c["tp"], c["tp"] + c["fn"]),
           "f1": fbeta_from_confusion(c, 1.0),
           "f2": fbeta_from_confusion(c, 2.0)}
    rank = proba if proba is not None else score
    if rank is not None and 0 < np.sum(y_true) < len(y_true):
        out["pr_auc"] = float(average_precision_score(y_true, rank))
        out["roc_auc"] = float(roc_auc_score(y_true, rank))
    if proba is not None:
        out["brier"] = float(brier_score_loss(y_true, proba))
    return out


def regression_metrics(y: np.ndarray, yhat: np.ndarray, clip: float, threshold: float = -6.0) -> dict:
    """Errors on the raw scale, on the clipped scale (max(., clip) on both sides) and on true high-risk events."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    yc, yhc = np.maximum(y, clip), np.maximum(yhat, clip)
    hr = y >= threshold
    return {
        "mae_raw": float(np.mean(np.abs(y - yhat))),
        "mae_clip": float(np.mean(np.abs(yc - yhc))),
        "rmse_clip": float(np.sqrt(np.mean((yc - yhc) ** 2))),
        "mae_high_risk": float(np.mean(np.abs(y[hr] - yhat[hr]))) if hr.any() else float("nan"),
        "mae_clip_nonfloor": float(np.mean(np.abs(yc[y > -30] - yhc[y > -30]))) if (y > -30).any() else float("nan"),
    }


def competition_loss(y: np.ndarray, yhat: np.ndarray, threshold: float = -6.0, clip_value: float = -6.001) -> dict:
    """ESA Kelvins loss L = MSE_HR / F2, predictions below the threshold clipped to ``clip_value``."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    yhat_c = np.where(yhat >= threshold, yhat, clip_value)
    hr = y >= threshold
    mse_hr = float(np.mean((y[hr] - yhat_c[hr]) ** 2)) if hr.any() else float("nan")
    f2 = fbeta_from_confusion(confusion(hr, yhat_c >= threshold), 2.0)
    return {"mse_hr": mse_hr, "f2_regression": f2, "competition_loss": mse_hr / f2 if f2 > 0 else float("inf")}


def reliability_curve(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> dict:
    """Quantile-binned reliability diagram data (equal-count bins are more stable with rare positives)."""
    proba = np.asarray(proba, float)
    edges = np.unique(np.quantile(proba, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.searchsorted(edges, proba, side="right") - 1, 0, len(edges) - 2)
    mean_pred, frac_pos, count = [], [], []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            mean_pred.append(float(proba[m].mean()))
            frac_pos.append(float(np.mean(np.asarray(y_true)[m])))
            count.append(int(m.sum()))
    return {"mean_predicted": mean_pred, "fraction_positive": frac_pos, "count": count}


def expected_calibration_error(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> float:
    """Count-weighted mean |predicted - observed| over equal-count bins (same bins as :func:`reliability_curve`)."""
    rc = reliability_curve(y_true, proba, n_bins)
    n = sum(rc["count"])
    if not n:
        return float("nan")
    return float(sum(c * abs(p - f) for p, f, c in zip(rc["mean_predicted"], rc["fraction_positive"], rc["count"])) / n)


def interval_metrics(y: np.ndarray, lower: np.ndarray, upper: np.ndarray, clip: float, threshold: float = -6.0) -> dict:
    """Empirical coverage and width of prediction intervals on the clipped scale (overall, high-risk, non-floor)."""
    y = np.asarray(y, float)
    yc = np.maximum(y, clip)
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    inside = (lower <= yc) & (yc <= upper)
    hr, nonfloor = y >= threshold, y > -30
    width = upper - lower
    return {"coverage": float(inside.mean()),
            "coverage_high_risk": float(inside[hr].mean()) if hr.any() else float("nan"),
            "coverage_nonfloor": float(inside[nonfloor].mean()) if nonfloor.any() else float("nan"),
            "width_mean": float(width.mean()), "width_median": float(np.median(width)),
            "width_high_risk": float(width[hr].mean()) if hr.any() else float("nan")}


def cluster_bootstrap_diff(metric_fn, a: dict, b: dict, clusters: np.ndarray, n_boot: int, seed: int) -> dict:
    """Paired bootstrap of ``metric_fn(**a) - metric_fn(**b)`` resampling whole clusters (chaser groups).

    ``a`` and ``b`` map argument names to per-event arrays aligned with ``clusters``. Resampling clusters keeps
    correlated events (same chaser) together, so the interval is not over-optimistic.
    """
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    point = metric_fn(**a) - metric_fn(**b)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[k] for k in pick])
        diffs[i] = metric_fn(**{k: v[idx] for k, v in a.items()}) - metric_fn(**{k: v[idx] for k, v in b.items()})
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return {"diff": float(point), "ci_low": float(lo), "ci_high": float(hi)}
