"""Phase 3 model zoo: LRP baseline, logistic regression, random forest, LightGBM (classification + regression).

Every classifier exposes ``fit(X, y)`` and ``score(X)`` (higher = riskier). Scores are turned into calibrated
probabilities and decisions by ``ml/evaluation/protocol.py``, never inside the model, so all models are treated
identically. Hyperparameters come from ``configs/baselines.yaml`` and are fixed a priori.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

LATEST_RISK = "last_risk"  # the latest input CDM's log10 Pc (feature table column)


def signed_log(x):
    """sign(x) * log10(1 + |x|): tames heavy tails (e.g. covariance determinants ~1e16) without fitting anything."""
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.log10(1.0 + np.abs(x))


class LRPScore:
    """Latest Risk Prediction: the score is the latest input CDM's log10 Pc (nothing is learned)."""

    def fit(self, X: pd.DataFrame, y) -> "LRPScore":
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return X[LATEST_RISK].to_numpy(float)

    predict = score  # regression form: yhat = latest risk


class SklearnScore:
    """Adapter: classifier -> positive-class probability (uncalibrated score); regressor -> prediction."""

    def __init__(self, estimator, is_classifier: bool, imbalance_param: str | None = None):
        self.estimator, self.is_classifier, self.imbalance_param = estimator, is_classifier, imbalance_param

    def fit(self, X: pd.DataFrame, y) -> "SklearnScore":
        y = np.asarray(y)
        if self.imbalance_param:  # LightGBM: weight positives by neg/pos of THIS training fold
            pos = max(int(y.sum()), 1)
            self.estimator.set_params(**{self.imbalance_param: (len(y) - pos) / pos})
        self.estimator.fit(X, y)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict_proba(X)[:, 1]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict(X)


@dataclass
class ModelSpec:
    name: str
    task: str  # "classification" | "regression"
    make: Callable[[], object]
    params: dict = field(default_factory=dict)
    calibrate: bool = True  # classification only: False -> fixed rule (score >= threshold), e.g. raw LRP


def classifier_specs(cfg: dict, seed: int, risk_threshold: float) -> list[ModelSpec]:
    lr, rf, gb = cfg["logistic_regression"], cfg["random_forest"], cfg["lightgbm"]
    return [
        ModelSpec("lrp", "classification", LRPScore, {"rule": f"latest risk >= {risk_threshold}"}, calibrate=False),
        ModelSpec("lrp_calibrated", "classification", LRPScore, {"score": "latest risk"}),
        ModelSpec("logistic_regression", "classification", lambda: SklearnScore(make_pipeline(
            FunctionTransformer(signed_log),
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(C=lr["C"], max_iter=lr["max_iter"], class_weight="balanced")), True), lr),
        ModelSpec("random_forest", "classification", lambda: SklearnScore(RandomForestClassifier(
            n_estimators=rf["n_estimators"], min_samples_leaf=rf["min_samples_leaf"], max_features=rf["max_features"],
            class_weight="balanced_subsample", n_jobs=rf["n_jobs"], random_state=seed), True), rf),
        ModelSpec("lightgbm", "classification", lambda: SklearnScore(
            LGBMClassifier(**gb, random_state=seed), True, imbalance_param="scale_pos_weight"), gb),
    ]


def regressor_specs(cfg: dict, seed: int) -> list[ModelSpec]:
    rf, gb = cfg["random_forest"], cfg["lightgbm"]
    return [
        ModelSpec("lrp", "regression", LRPScore, {"rule": "yhat = latest risk"}),
        ModelSpec("random_forest", "regression", lambda: SklearnScore(RandomForestRegressor(
            n_estimators=rf["n_estimators"], min_samples_leaf=rf["min_samples_leaf"], max_features=rf["max_features"],
            n_jobs=rf["n_jobs"], random_state=seed), False), rf),
        ModelSpec("lightgbm", "regression", lambda: SklearnScore(
            LGBMRegressor(**gb, random_state=seed), False), gb),
    ]
