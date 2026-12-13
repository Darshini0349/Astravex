"""Turn long-format out-of-fold predictions into metric tables and paired comparisons vs LRP.

Pooling rules (each event is predicted exactly once per pool):
* S1: the official test set.               * S2: one pool per repeat (all 5 folds) -> mean +- std over repeats.
* S3: all leave-mission-out folds pooled.  * S4: one pool per test year, plus all years pooled.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml.evaluation.metrics import (
    classification_metrics,
    cluster_bootstrap_diff,
    competition_loss,
    confusion,
    fbeta_from_confusion,
    regression_metrics,
)


def _pools(preds: pd.DataFrame):
    for (split, repeat), g in preds.groupby(["split", "repeat"], sort=True):
        if split == "S4":
            for year, gy in g.groupby("fold"):
                yield split, f"{year}", gy
            yield split, "all years", g
        else:
            yield split, ("official" if split == "S1" else f"r{repeat}" if split == "S2" else "pooled"), g


def metric_rows(preds: pd.DataFrame, clip: float, threshold: float) -> pd.DataFrame:
    rows = []
    for split, pool, g in _pools(preds):
        for (task, model, variant), m in g.groupby(["task", "model", "variant"], sort=False):
            y = m["y_true"].to_numpy(float)
            base = {"split": split, "pool": pool, "task": task, "model": model, "variant": variant, "n": len(m),
                    "n_high_risk": int((y >= threshold).sum())}
            if task == "classification":
                proba = m["proba"].to_numpy(float) if m["proba"].notna().all() else None
                score = m["score"].to_numpy(float)
                rows.append({**base, **classification_metrics(m["y_high"].to_numpy(bool), m["hard"].to_numpy(bool),
                                                               proba=proba, score=score)})
            else:
                yhat = m["yhat"].to_numpy(float)
                rows.append({**base, **regression_metrics(y, yhat, clip, threshold), **competition_loss(y, yhat, threshold)})
    return pd.DataFrame(rows)


def aggregate_s2(rows: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    s2 = rows[rows["split"] == "S2"]
    agg = s2.groupby(["task", "model", "variant"], sort=False)[metrics].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    return agg.reset_index()


def _f2(y_high, hard):
    return fbeta_from_confusion(confusion(y_high, hard), 2.0)


def _pr_auc(y_high, rank):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y_high, rank)) if 0 < y_high.sum() < len(y_high) else np.nan


def _mae_clip(y, yhat, clip):
    return float(np.mean(np.abs(np.maximum(y, clip) - np.maximum(yhat, clip))))


def _mse_hr(y, yhat, threshold=-6.0, clip_value=-6.001):
    return competition_loss(y, yhat, threshold, clip_value)["mse_hr"]


def _rank(m: pd.DataFrame) -> np.ndarray:
    """Ranking used for PR-AUC: the calibrated probability when available, else the raw score (e.g. LRP)."""
    return m["proba"].to_numpy(float) if m["proba"].notna().all() else m["score"].to_numpy(float)


def paired_vs_lrp(preds: pd.DataFrame, events: pd.DataFrame, split: str, repeat: int, clip: float,
                  n_boot: int, seed: int) -> pd.DataFrame:
    """Paired cluster-bootstrap differences (model - LRP) on one pool. Clusters = chaser groups.

    Classification: F2 (hard labels) and PR-AUC (ranking; LRP ranks by latest risk).
    Regression: MAE on the clipped scale and the competition MSE_HR (lower is better for both).
    """
    return paired_vs_reference(preds, events, split, repeat, clip, n_boot, seed, reference="lrp")


def paired_vs_reference(preds: pd.DataFrame, events: pd.DataFrame, split: str, repeat: int, clip: float,
                        n_boot: int, seed: int, reference: str = "lrp", reference_variant: str = "none",
                        include: list[str] | None = None) -> pd.DataFrame:
    """Paired cluster-bootstrap differences (model - ``reference``) on one pool, e.g. sequence models vs LightGBM.

    ``reference_variant`` selects the reference's regression target variant (classification rows use "none").
    ``include`` restricts the compared models; the reference model's other variants are never compared.
    """
    pool = preds[(preds["split"] == split) & (preds["repeat"] == repeat)]
    out = []
    for task in ("classification", "regression"):
        t = pool[pool["task"] == task]
        rv = "none" if task == "classification" else reference_variant
        ref = t[(t["model"] == reference) & (t["variant"] == rv)].set_index("event_key").sort_index()
        if ref.empty:
            continue
        clusters = events.loc[ref.index, "chaser_group"].to_numpy()
        others = t[t["model"] != reference]
        if include is not None:
            others = others[others["model"].isin(include)]
        for (model, variant), m in others.groupby(["model", "variant"], sort=False):
            m = m.set_index("event_key").loc[ref.index]
            if task == "classification":
                yh = ref["y_high"].to_numpy(bool)
                specs = [("f2", _f2, {"y_high": yh, "hard": m["hard"].to_numpy(bool)},
                          {"y_high": yh, "hard": ref["hard"].to_numpy(bool)}),
                         ("pr_auc", _pr_auc, {"y_high": yh, "rank": _rank(m)},
                          {"y_high": yh, "rank": _rank(ref)})]
            else:
                y = ref["y_true"].to_numpy(float)
                specs = [("mae_clip", lambda y, yhat: _mae_clip(y, yhat, clip), {"y": y, "yhat": m["yhat"].to_numpy(float)},
                          {"y": y, "yhat": ref["yhat"].to_numpy(float)}),
                         ("mse_hr", _mse_hr, {"y": y, "yhat": m["yhat"].to_numpy(float)},
                          {"y": y, "yhat": ref["yhat"].to_numpy(float)})]
            for name, fn, a, b in specs:
                res = cluster_bootstrap_diff(fn, a, b, clusters, n_boot, seed)
                out.append({"split": split, "repeat": repeat, "task": task, "model": model, "variant": variant,
                            "metric": name, "reference": reference, **res})
    return pd.DataFrame(out)
