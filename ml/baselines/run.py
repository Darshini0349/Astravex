"""Run the Phase 3 baseline experiments on splits S1-S4 and track them in MLflow.

Outputs (git-ignored): ``data/experiments/phase3/{predictions,metrics,paired_vs_lrp}.parquet`` and MLflow runs in
``mlruns/`` (SQLite backend). The report is generated separately by ``python -m ml.evaluation.report_phase3``.

Usage::

    python -m ml.baselines.run                 # all splits (~20-30 min on a laptop CPU)
    python -m ml.baselines.run --splits S1 S4  # subset
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ml.baselines.models import classifier_specs, regressor_specs
from ml.config import REPO_ROOT, load_config
from ml.evaluation.protocol import fit_predict_classifier, fit_predict_regressor, iter_folds
from ml.evaluation.summary import metric_rows, paired_vs_lrp
from ml.utils.logging import get_logger

log = get_logger(__name__)
BASELINES_CONFIG = REPO_ROOT / "configs" / "baselines.yaml"
OUT_DIR = REPO_ROOT / "data" / "experiments" / "phase3"


def load_baselines_config(path: Path = BASELINES_CONFIG) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def run(which: list[str]) -> dict:
    cfg, bcfg = load_config(), load_baselines_config()
    seed, prot, reg = bcfg["seed"], bcfg["protocol"], bcfg["regression"]
    thr = cfg.problem.high_risk_log10_threshold
    D = cfg.model_ready_dir
    events, splits, X = (pd.read_parquet(D / f) for f in ("events.parquet", "splits.parquet", "features.parquet"))
    y_reg = events["y_log10_pc"]
    y_cls = events["y_high_risk"].astype(int)
    groups = events["chaser_group"]
    cls_specs, reg_specs = classifier_specs(bcfg["models"], seed, thr), regressor_specs(bcfg["models"], seed)
    variants = {"lrp": ["none"], "random_forest": ["clip", "delta"],
                "lightgbm": reg["target_variants"] + reg.get("exploratory_variants", [])}

    parts, t0 = [], time.time()
    folds = list(iter_folds(events, splits, which, prot["s2_repeats_used"], cfg.splits.s4_test_years,
                            cfg.splits.s4_embargo_days))
    for i, fold in enumerate(folds, 1):
        X_tr, X_te = X.loc[fold.train], X.loc[fold.test]
        yc_tr, yr_tr = y_cls.loc[fold.train].to_numpy(), y_reg.loc[fold.train].to_numpy(float)
        common = {"split": fold.split, "repeat": fold.repeat, "fold": fold.fold, "event_key": fold.test.to_numpy(),
                  "y_true": y_reg.loc[fold.test].to_numpy(float), "y_high": y_cls.loc[fold.test].to_numpy(bool)}
        for spec in cls_specs:
            r = fit_predict_classifier(spec, X_tr, yc_tr, groups.loc[fold.train].to_numpy(), X_te, prot,
                                       seed + fold.repeat, thr)
            parts.append(pd.DataFrame({**common, "task": "classification", "model": spec.name, "variant": "none",
                                       "score": r["score"], "proba": r["proba"] if r["proba"] is not None else np.nan,
                                       "hard": r["hard"], "threshold": r["threshold"], "yhat": np.nan}))
        for spec in reg_specs:
            for v in variants[spec.name]:
                yhat = fit_predict_regressor(spec, X_tr, yr_tr, X_te, "raw" if v == "none" else v, reg["clip_eval"])
                parts.append(pd.DataFrame({**common, "task": "regression", "model": spec.name, "variant": v,
                                           "score": np.nan, "proba": np.nan, "hard": np.nan, "threshold": np.nan,
                                           "yhat": yhat}))
        log.info("fold %d/%d done (%s r%d f%s, %d test events) after %.0fs", i, len(folds), fold.split, fold.repeat,
                 fold.fold, len(fold.test), time.time() - t0)

    preds = pd.concat(parts, ignore_index=True)
    rows = metric_rows(preds, reg["clip_eval"], thr)
    paired = pd.concat([paired_vs_lrp(preds, events, s, 0, reg["clip_eval"], prot["bootstrap_samples"], seed)
                        for s in ("S1", "S2") if s in which], ignore_index=True) if {"S1", "S2"} & set(which) else pd.DataFrame()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(OUT_DIR / "predictions.parquet", index=False)
    rows.to_parquet(OUT_DIR / "metrics.parquet", index=False)
    paired.to_parquet(OUT_DIR / "paired_vs_lrp.parquet", index=False)
    meta = {"splits": which, "folds": len(folds), "runtime_s": round(time.time() - t0, 1), "config": bcfg}
    (OUT_DIR / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log_to_mlflow(rows, bcfg, meta)
    return meta


def mlflow_experiment(name: str):
    """Point MLflow at the repo's SQLite store (or MLFLOW_TRACKING_URI) and select/create experiment ``name``."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    mlruns = REPO_ROOT / "mlruns"
    mlruns.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(mlruns / 'mlflow.db').as_posix()}"))
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(mlruns / "artifacts").as_uri())
    mlflow.set_experiment(name)
    return mlflow


def log_to_mlflow(rows: pd.DataFrame, bcfg: dict, meta: dict, name: str = "sw5-phase3-baselines") -> None:
    """One MLflow run per (task, model, variant) with per-split mean metrics. ``bcfg`` needs seed/protocol/models."""
    mlflow = mlflow_experiment(name)
    numeric = [c for c in rows.columns if c not in ("split", "pool", "task", "model", "variant")
               and pd.api.types.is_numeric_dtype(rows[c])]
    for (task, model, variant), g in rows.groupby(["task", "model", "variant"], sort=False):
        with mlflow.start_run(run_name=f"{task}-{model}-{variant}"):
            mlflow.log_params({"task": task, "model": model, "target_variant": variant, "seed": bcfg["seed"],
                               **{f"protocol.{k}": v for k, v in bcfg["protocol"].items()},
                               **{f"model.{k}": v for k, v in bcfg["models"].get(model, {}).items()}})
            for split, gs in g.groupby("split"):
                means = gs[numeric].mean(numeric_only=True)
                mlflow.log_metrics({f"{split}.{k}": float(v) for k, v in means.items() if np.isfinite(v)})
            mlflow.log_dict(meta, "run_meta.json")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", nargs="+", default=["S1", "S2", "S3", "S4"], choices=["S1", "S2", "S3", "S4"])
    meta = run(p.parse_args().splits)
    print(json.dumps({k: meta[k] for k in ("splits", "folds", "runtime_s")}, indent=2))


if __name__ == "__main__":
    main()
