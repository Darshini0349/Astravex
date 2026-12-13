"""Access to the deployed model package: loaded lazily, once per process, from ``SW5_MODEL_DIR``.

Packages are joblib pickles: the API only loads packages from its own model directory (``SW5_MODEL_DIR``), which must
contain packages produced by ``python -m ml.serving.train_final``. Never point it at files from elsewhere.
"""
from __future__ import annotations

import math
import threading
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ml.serving.package import PACKAGE_FILE, ModelPackage, load_package

PREDICTION_FIELDS = ("p_high_risk", "classifier_score", "high_risk_alarm", "decision_threshold", "predicted_log10_pc",
                     "interval_low", "interval_high", "conformal_q", "latest_input_log10_pc", "ood", "ood_reasons",
                     "recommendation", "recommendation_reason")
TOP_K = 10


class ModelUnavailable(RuntimeError):
    """No usable model package (message is safe to show)."""


def json_safe(obj):
    """Recursively convert numpy/pandas values to JSON types; non-finite floats become None."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, (datetime, date, pd.Timestamp)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def prediction_records(pred: pd.DataFrame) -> list[dict]:
    """Rows of :meth:`ModelPackage.predict` as JSON-ready dicts."""
    out = []
    for row in pred.to_dict("records"):
        rec = {k: json_safe(row[k]) for k in PREDICTION_FIELDS if k != "ood_reasons"}
        reasons = row["ood_reasons"]
        rec["ood_reasons"] = [str(r) for r in reasons] if isinstance(reasons, (list, tuple, np.ndarray)) else []
        rec["high_risk_alarm"], rec["ood"] = bool(row["high_risk_alarm"]), bool(row["ood"])
        rec["recommendation"], rec["recommendation_reason"] = str(row["recommendation"]), str(row["recommendation_reason"])
        out.append(rec)
    return out


class ModelService:
    def __init__(self, model_dir: Path, version: str | None = None):
        self.model_dir = Path(model_dir)
        self.requested_version = version
        self._pkg: ModelPackage | None = None
        self._lock = threading.Lock()

    def load(self) -> ModelPackage:
        if self._pkg is None:
            with self._lock:
                if self._pkg is None:
                    try:
                        self._pkg = load_package(self.requested_version, self.model_dir)
                    except Exception as e:  # missing files, wrong type, incompatible pickle
                        raise ModelUnavailable(f"model package unavailable: {e}") from e
        return self._pkg

    @property
    def package(self) -> ModelPackage:
        return self.load()

    def use(self, pkg: ModelPackage) -> None:
        """Serve an in-memory package (tests, CLI)."""
        self._pkg = pkg

    def status(self) -> tuple[str | None, str | None]:
        try:
            return self.load().version, None
        except ModelUnavailable as e:
            return None, str(e)

    def available_versions(self) -> list[str]:
        if not self.model_dir.is_dir():
            return []
        return sorted((p.name for p in self.model_dir.iterdir() if (p / PACKAGE_FILE).is_file()), reverse=True)

    def score(self, X: pd.DataFrame, pkg: ModelPackage | None = None) -> tuple[list[dict], list[dict]]:
        """Predictions and explanations for a feature table (one entry per row)."""
        pkg = pkg or self.package
        return prediction_records(pkg.predict(X)), json_safe(pkg.explain(X, top_k=TOP_K))
