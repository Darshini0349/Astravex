"""The deployable SW-5 model package: calibrated high-risk classifier + conformal interval regressor + OOD check +
three-way decision policy, with per-event explanations.

:func:`fit_package` is used both per outer fold by the Phase 5 evaluation (``ml/explainability/run.py``) and once on
all eligible events by ``python -m ml.serving.train_final``, so the pipeline that is evaluated is the one deployed.

Packages are saved with joblib (pickle). **Only load packages you produced yourself**: unpickling runs code.
"""
from __future__ import annotations

import json
import platform
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ml.baselines.models import LATEST_RISK, classifier_specs
from ml.config import REPO_ROOT
from ml.decision_policy.ood import RangeOOD
from ml.decision_policy.policy import PolicyConfig, recommend
from ml.evaluation.protocol import FittedClassifier, fit_classifier
from ml.explainability.conformal import CQRegressor
from ml.explainability.shap_explain import contributions, top_contributions

SAVED_MODELS = REPO_ROOT / "ml" / "saved_models"
PACKAGE_FILE, METADATA_FILE, LATEST_POINTER = "package.joblib", "metadata.json", "LATEST"


@dataclass
class ModelPackage:
    version: str
    feature_names: list[str]
    classifier: FittedClassifier
    regressor: CQRegressor
    ood: RangeOOD
    policy: PolicyConfig
    config: dict
    metadata: dict = field(default_factory=dict)

    def _align(self, X: pd.DataFrame) -> pd.DataFrame:
        """Feature table in training column order; absent columns become NaN (e.g. API inputs)."""
        return X.reindex(columns=self.feature_names).astype("float64")

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        X = self._align(X)
        cls = self.classifier.predict(X)
        reg = self.regressor.predict(X, X[LATEST_RISK].to_numpy(float))
        ood, ood_reasons = self.ood.check(X)
        rec, why = recommend(reg["lower"], reg["upper"], ood, cls["hard"], self.policy)
        return pd.DataFrame({
            "p_high_risk": cls["proba"] if cls["proba"] is not None else np.full(len(X), np.nan),
            "classifier_score": cls["score"],
            "high_risk_alarm": np.asarray(cls["hard"], bool),
            "decision_threshold": float(cls["threshold"]),
            "predicted_log10_pc": reg["point"].to_numpy(),
            "interval_low": reg["lower"].to_numpy(),
            "interval_high": reg["upper"].to_numpy(),
            "conformal_q": reg["q"].to_numpy(),
            "latest_input_log10_pc": X[LATEST_RISK].to_numpy(float),
            "ood": ood,
            "ood_reasons": ood_reasons,
            "recommendation": rec,
            "recommendation_reason": why,
        }, index=X.index)

    def explain(self, X: pd.DataFrame, top_k: int = 8) -> list[dict]:
        """Top-k TreeSHAP contributions to the classifier's raw score, one dict per event."""
        X = self._align(X)
        values, base = contributions(self.classifier.model, X)
        return [{"base_value": float(base[i]), "target": "high-risk classifier raw score (log-odds, before calibration)",
                 "contributions": top_contributions(values[i], X.iloc[i], top_k)} for i in range(len(X))]

    # ------------------------------------------------------------------ persistence
    def save(self, root: Path = SAVED_MODELS, set_latest: bool = True) -> Path:
        out = Path(root) / self.version
        out.mkdir(parents=True, exist_ok=False)
        joblib.dump(self, out / PACKAGE_FILE)
        (out / METADATA_FILE).write_text(json.dumps(self.describe(), indent=2, default=str), encoding="utf-8")
        if set_latest:
            (Path(root) / LATEST_POINTER).write_text(self.version + "\n", encoding="utf-8")
        return out

    def describe(self) -> dict:
        return {"version": self.version, "n_features": len(self.feature_names),
                "classifier": {"model": self.config["classifier"]["model"], "threshold": self.classifier.threshold,
                               "calibration": self.config["classifier"]["calibration"]},
                "regressor": {"alpha": self.regressor.alpha, "target": self.regressor.target,
                              "clip": self.regressor.clip, "min_bin_size": getattr(self.regressor, "min_bin_size", None),
                              "conformal_q_global": getattr(self.regressor, "q_", None),
                              "mondrian_edges": self.regressor.mondrian_edges,
                              "conformal_q_by_bin": getattr(self.regressor, "q_bins_", None),
                              "calibration_events_by_bin": getattr(self.regressor, "bin_counts_", None),
                              "calibration_bin_groups": getattr(self.regressor, "bin_groups_", None),
                              "oof_coverage": getattr(self.regressor, "oof_coverage_", None)},
                "policy": vars(self.policy), "ood": {"features": self.ood.features, "quantiles": self.ood.quantiles},
                **self.metadata}


def fit_package(X: pd.DataFrame, y_reg: np.ndarray, y_cls: np.ndarray, groups: np.ndarray, ucfg: dict,
                model_params: dict, risk_threshold: float, version: str | None = None,
                metadata: dict | None = None) -> ModelPackage:
    """Fit every component on the given (training) events only."""
    seed = int(ucfg["seed"])
    c = ucfg["classifier"]
    specs = {s.name: s for s in classifier_specs(model_params, seed, risk_threshold)}
    if c["model"] not in specs or not specs[c["model"]].calibrate:
        raise ValueError(f"classifier must be a calibrated Phase 3 model, got {c['model']!r}")
    y_cls = np.asarray(y_cls, int)
    clf = fit_classifier(specs[c["model"]], X, y_cls, groups, {"inner_folds": c["inner_folds"],
                                                                  "calibration": c["calibration"]}, seed, risk_threshold)
    r = ucfg["regression"]
    reg = CQRegressor(r["lightgbm"], alpha=r["alpha"], clip=r["clip"], target=r["target"],
                      n_folds=r["calibration_folds"], seed=seed, threshold=risk_threshold,
                      mondrian_edges=r.get("mondrian_edges"), min_bin_size=int(r.get("min_bin_size", 50)))
    reg.fit(X, y_reg, X[LATEST_RISK].to_numpy(float), groups)
    o = ucfg["ood"]
    ood = RangeOOD(o["features"], tuple(o["quantiles"]), o["max_missing_fraction"]).fit(X)
    version = version or f"sw5-{c['model']}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    meta = {"created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n_training_events": int(len(X)), "n_training_high_risk": int(y_cls.sum()),
            "python": platform.python_version(), **(metadata or {})}
    return ModelPackage(version, list(X.columns), clf, reg, ood, PolicyConfig.from_dict(ucfg["policy"]), ucfg, meta)


def latest_version(root: Path = SAVED_MODELS) -> str | None:
    p = Path(root) / LATEST_POINTER
    return p.read_text(encoding="utf-8").strip() if p.exists() else None


def load_package(version: str | None = None, root: Path = SAVED_MODELS) -> ModelPackage:
    version = version or latest_version(root)
    if not version:
        raise FileNotFoundError(f"no saved model in {root}: run `python -m ml.serving.train_final` first")
    path = Path(root) / version / PACKAGE_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    pkg = joblib.load(path)
    if not isinstance(pkg, ModelPackage):
        raise TypeError(f"{path} does not contain a ModelPackage")
    return pkg
