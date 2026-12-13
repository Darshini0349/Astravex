"""Leakage-safe experiment protocol shared by every model (Phase 3+).

Classification, per outer training fold:
  1. inner StratifiedGroupKFold (groups = chaser groups) -> out-of-fold (OOF) raw scores on the training fold;
  2. a calibrator (isotonic / sigmoid) is fitted on those OOF scores only;
  3. the decision threshold maximises F2 on the calibrated OOF probabilities (recall-weighted, as in the ESA metric);
  4. the model is refitted on the whole training fold and applied to the test fold.
The test fold never influences calibration, threshold or hyperparameters.

Regression: the model is fitted on a transformed target (floor-handling variant) and predictions are mapped back:
  raw   -> y                                   (keeps the -30 sentinel)
  clip  -> max(y, c)                           (c = clip_eval, e.g. -10)
  delta -> max(y, c) - max(latest, c), predicted value = max(latest, c) + delta_hat
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from ml.baselines.models import LATEST_RISK, ModelSpec
from ml.data_processing.splits import s4_partition
from ml.evaluation.metrics import confusion, fbeta_from_confusion


@dataclass
class Fold:
    split: str
    repeat: int
    fold: str
    train: pd.Index
    test: pd.Index


def iter_folds(events: pd.DataFrame, splits: pd.DataFrame, which: list[str], s2_repeats: int,
               s4_years: list[int], s4_embargo: int) -> Iterator[Fold]:
    """Yield outer folds (event_key indices) for the requested split families."""
    el = events.index[events["eligible"]]
    if "S1" in which:
        s1 = splits.loc[el, "s1"]
        yield Fold("S1", 0, "official", s1.index[s1 == "train"], s1.index[s1 == "test"])
    if "S2" in which:
        for r in range(s2_repeats):
            col = splits.loc[el, f"s2_r{r}"]
            for f in sorted(col.dropna().unique()):
                yield Fold("S2", r, str(int(f)), col.index[col != f], col.index[col == f])
    if "S3" in which:
        col = splits.loc[el, "s3_fold"]
        for f in sorted(col.dropna().unique()):
            yield Fold("S3", 0, str(int(f)), col.index[col != f], col.index[col == f])
    if "S4" in which:
        for y in s4_years:
            tr, te = s4_partition(events, splits, y, s4_embargo)
            yield Fold("S4", 0, str(y), tr, te)


def best_threshold(y: np.ndarray, p: np.ndarray, beta: float = 2.0) -> float:
    """Probability threshold maximising F-beta on (y, p); ties -> lowest threshold (favours recall)."""
    best_t, best_f = 0.5, -1.0
    for t in np.unique(p):
        f = fbeta_from_confusion(confusion(y, p >= t), beta)
        if f > best_f + 1e-12:
            best_t, best_f = float(t), f
    return best_t


class Calibrator:
    """Maps raw scores to probabilities. Fitted on out-of-fold scores only; picklable, so it can be saved inside a
    model package (``ml/serving/package.py``)."""

    def __init__(self, kind: str):
        if kind not in ("isotonic", "sigmoid"):
            raise ValueError(f"unknown calibration {kind!r}")
        self.kind = kind

    def fit(self, scores: np.ndarray, y: np.ndarray) -> "Calibrator":
        scores, y = np.asarray(scores, float), np.asarray(y, int)
        if self.kind == "isotonic":
            self._model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(scores, y)
        else:
            self._model = LogisticRegression(C=1e6, max_iter=1000).fit(scores.reshape(-1, 1), y)
        return self

    def __call__(self, scores: np.ndarray) -> np.ndarray:
        s = np.asarray(scores, float)
        if self.kind == "isotonic":
            return self._model.predict(s)
        return self._model.predict_proba(s.reshape(-1, 1))[:, 1]


@dataclass
class FittedClassifier:
    """A classifier fitted under the protocol: ``model`` refitted on the whole training fold; ``calibrator`` and the
    F2 ``threshold`` fitted on inner out-of-fold scores of that same training fold. For a fixed rule (``calibrator``
    is None) the threshold applies to the raw score, e.g. LRP: latest risk >= -6."""

    model: object
    calibrator: Calibrator | None
    threshold: float
    oof_scores: np.ndarray | None = None

    def predict(self, X: pd.DataFrame) -> dict:
        """Score, calibrated probability (None for fixed rules), hard label and the threshold used."""
        s = np.asarray(self.model.score(X), float)
        if self.calibrator is None:
            return {"score": s, "proba": None, "hard": s >= self.threshold, "threshold": self.threshold}
        p = self.calibrator(s)
        return {"score": s, "proba": p, "hard": p >= self.threshold, "threshold": self.threshold}


def inner_oof_scores(make, X_tr: pd.DataFrame, y_tr: np.ndarray, g_tr: np.ndarray, n_folds: int,
                     seed: int) -> np.ndarray:
    """Out-of-fold raw scores on the training fold from an inner StratifiedGroupKFold (groups = chaser groups)."""
    inner = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof = np.full(len(y_tr), np.nan)
    for itr, iva in inner.split(X_tr, y_tr, groups=g_tr):
        oof[iva] = make().fit(X_tr.iloc[itr], y_tr[itr]).score(X_tr.iloc[iva])
    return oof


def fit_classifier(spec: ModelSpec, X_tr: pd.DataFrame, y_tr: np.ndarray, g_tr: np.ndarray, protocol: dict,
                   seed: int, risk_threshold: float) -> FittedClassifier:
    """Fit one classifier under the protocol (module docstring). Only training-fold data is used."""
    if not spec.calibrate:  # fixed rule on the raw score, e.g. LRP: latest risk >= -6
        return FittedClassifier(spec.make().fit(X_tr, y_tr), None, risk_threshold)
    oof = inner_oof_scores(spec.make, X_tr, y_tr, g_tr, protocol["inner_folds"], seed)
    calibrator = Calibrator(protocol["calibration"]).fit(oof, y_tr)
    thr = best_threshold(y_tr, calibrator(oof))
    return FittedClassifier(spec.make().fit(X_tr, y_tr), calibrator, thr, oof)


def fit_predict_classifier(spec: ModelSpec, X_tr: pd.DataFrame, y_tr: np.ndarray, g_tr: np.ndarray,
                           X_te: pd.DataFrame, protocol: dict, seed: int, risk_threshold: float) -> dict:
    """Returns test-fold arrays: score (raw), proba (calibrated or None), hard (bool), plus the chosen threshold."""
    return fit_classifier(spec, X_tr, y_tr, g_tr, protocol, seed, risk_threshold).predict(X_te)


def regression_target(y: np.ndarray, latest: np.ndarray, variant: str, clip: float) -> np.ndarray:
    if variant == "raw":
        return y
    if variant == "clip":
        return np.maximum(y, clip)
    if variant == "delta":
        return np.maximum(y, clip) - np.maximum(latest, clip)
    raise ValueError(f"unknown target variant {variant!r}")


def regression_inverse(pred: np.ndarray, latest: np.ndarray, variant: str, clip: float) -> np.ndarray:
    return np.maximum(latest, clip) + pred if variant == "delta" else pred


LOSS_SUFFIXES = {"l1": "regression_l1"}  # e.g. "clip_l1": clipped target, absolute-error (median) objective


def fit_predict_regressor(spec: ModelSpec, X_tr: pd.DataFrame, y_tr: np.ndarray, X_te: pd.DataFrame,
                          variant: str, clip: float) -> np.ndarray:
    """``variant`` = target transform, optionally with a loss suffix (``clip_l1``): L1 predicts the conditional
    median, which suits the bimodal outcome (risk either stays high or collapses to the floor)."""
    target, _, loss = variant.partition("_")
    lat_tr, lat_te = X_tr[LATEST_RISK].to_numpy(float), X_te[LATEST_RISK].to_numpy(float)
    model = spec.make()
    if loss:
        model.estimator.set_params(objective=LOSS_SUFFIXES[loss])
    model.fit(X_tr, regression_target(y_tr, lat_tr, target, clip))
    return regression_inverse(model.predict(X_te), lat_te, target, clip)
