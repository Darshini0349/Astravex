"""Train the deployable model package on all eligible ESA events and save it under ``ml/saved_models/<version>/``.

The package is the one evaluated fold by fold in ``python -m ml.explainability.run`` (same :func:`fit_package`), now
fitted on every eligible event (train + test files, 216 high-risk events). When the Phase 5 evaluation exists, its
headline held-out numbers are stored in the package metadata, so the API and dashboard can show how the model
performed on data it had not seen. ``ml/saved_models/LATEST`` points to the newest package.

Usage::

    python -m ml.serving.train_final
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ml.baselines.run import load_baselines_config
from ml.config import load_config
from ml.data_processing.ingest import _git_commit
from ml.explainability.run import OUT_DIR as PHASE5_DIR
from ml.explainability.run import POLICY_VARIANTS, load_uncertainty_config
from ml.serving.package import fit_package
from ml.utils.logging import get_logger

log = get_logger(__name__)
HEADLINE_POOLS = [("S2", "r0"), ("S1", "official"), ("S4", "all years")]


def headline_metrics() -> dict:
    """Held-out Phase 5 numbers per pool ({} when the evaluation has not been run)."""
    if not (PHASE5_DIR / "metrics.parquet").exists():
        return {}
    m = pd.read_parquet(PHASE5_DIR / "metrics.parquet")
    pol = pd.read_parquet(PHASE5_DIR / "policy.parquet")
    deployed = list(POLICY_VARIANTS)[-1]
    out = {}
    for split, pool in HEADLINE_POOLS:
        r = m[(m["split"] == split) & (m["pool"] == pool)]
        p = pol[(pol["split"] == split) & (pol["pool"] == pool) & (pol["policy"] == deployed)]
        if r.empty:
            continue
        r = r.iloc[0]
        row = {k: float(r[k]) for k in ("clf_f2", "clf_pr_auc", "clf_brier", "clf_ece", "lrp_f2", "coverage",
                                        "coverage_high_risk", "width_median", "point_mae_clip", "lrp_mae_clip",
                                        "ood_rate") if k in r and np.isfinite(r[k])}
        row.update(n_events=int(r["n"]), n_high_risk=int(r["n_high_risk"]))
        if len(p):
            p = p.iloc[0]
            row.update(review_rate=float(p["review_rate"]), missed_high_risk=int(p["missed_high_risk"]),
                       n_manoeuvre=int(p["n_manoeuvre"]), n_review=int(p["n_review"]))
        out[f"{split} {pool}"] = row
    return out


def train() -> str:
    cfg, ucfg, bcfg = load_config(), load_uncertainty_config(), load_baselines_config()
    D = cfg.model_ready_dir
    events, X = pd.read_parquet(D / "events.parquet"), pd.read_parquet(D / "features.parquet")
    el = events.index[events["eligible"]]
    manifest = json.loads((D / "manifest.json").read_text(encoding="utf-8"))
    log.info("fitting the package on %d eligible events (%d high risk)", len(el),
             int(events.loc[el, "y_high_risk"].sum()))
    pkg = fit_package(X.loc[el], events.loc[el, "y_log10_pc"].to_numpy(float),
                      events.loc[el, "y_high_risk"].astype(int).to_numpy(), events.loc[el, "chaser_group"].to_numpy(),
                      ucfg, bcfg["models"], cfg.problem.high_risk_log10_threshold,
                      metadata={"evaluation_held_out": headline_metrics(), "code_commit": _git_commit(),
                                "training_data": {"dataset": "ESA Kelvins Collision Avoidance Challenge "
                                                             f"(doi:{cfg.esa_kelvins.doi}, {cfg.esa_kelvins.license})",
                                                  "model_ready_built": manifest.get("created_at_utc"),
                                                  "eligible_events": int(len(el))},
                                "problem": json.loads(cfg.problem.model_dump_json())})
    path = pkg.save()
    log.info("saved %s (conformal q by bin %s)", path, pkg.regressor.q_bins_)
    return pkg.version


def main() -> None:
    print(train())


if __name__ == "__main__":
    main()
