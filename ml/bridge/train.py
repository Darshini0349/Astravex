"""Train the bridge model: LightGBM on ESA Kelvins events using only live-computable features (see features.py).

Protocol (same as the main model): one row per labelled event, from the latest CDM issued >= 2 days before TCA;
label = final CDM log10 Pc >= -6 (final CDM within 1 day of TCA); 5-fold stratified CV over events (each event is its
own group); isotonic calibration fitted on inner out-of-fold scores; alarm threshold F2-optimal on out-of-fold
probabilities. Compared with the physics-only rule "latest Pc >= 1e-6" (and that rule with its own tuned threshold).

Run inside the API image so the saved model matches the served library versions:
  docker run --rm --cpus 2 -v ./data:/app/data:ro -v ./ml/saved_models:/app/ml/saved_models -v ./ml/bridge:/app/ml/bridge:ro sw5-api python -m ml.bridge.train
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, fbeta_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold

from ml.bridge.features import FEATURES, MIN_TTCA_D, row

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/esa_kelvins/extracted/Collision Avoidance Challenge - Dataset/raw_data/raw_data_2015-2019.gz"
OUT = ROOT / "ml/saved_models/bridge"
COLS = ["event_id", "time_to_tca", "risk", "miss_distance", "relative_speed", "t_h_apo", "t_h_per", "c_h_apo", "c_h_per",
        "t_j2k_inc", "c_j2k_inc", "t_j2k_ecc", "c_j2k_ecc", "c_time_lastob_start"]
PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=20, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, reg_lambda=1.0, n_jobs=2, verbose=-1, random_state=0)


def dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = pd.read_csv(RAW, usecols=COLS, compression="gzip")
    final = raw.loc[raw.groupby("event_id").time_to_tca.idxmin()].set_index("event_id")
    inputs = raw[raw.time_to_tca >= MIN_TTCA_D]
    latest = inputs.loc[inputs.groupby("event_id").time_to_tca.idxmin()].set_index("event_id")
    ok = final.index[(final.time_to_tca <= 1.0)].intersection(latest.index)
    latest, final = latest.loc[ok], final.loc[ok]
    X = np.array([row(r.miss_distance, r.relative_speed / 1000, r.risk, r.time_to_tca, r.t_h_apo, r.t_h_per, r.c_h_apo,
                      r.c_h_per, r.t_j2k_inc, r.c_j2k_inc, r.t_j2k_ecc, r.c_j2k_ecc, r.c_time_lastob_start)
                  for r in latest.itertuples()], dtype=float)
    y = (final.risk.to_numpy() >= -6.0).astype(int)
    return X, y, latest.risk.to_numpy()


def fit_calibrated(X, y, seed=0):
    """LightGBM fitted on all of X, plus an isotonic map fitted on its inner 3-fold out-of-fold scores."""
    inner = np.zeros(len(y))
    for tr, te in StratifiedKFold(3, shuffle=True, random_state=seed).split(X, y):
        inner[te] = lgb.LGBMClassifier(**PARAMS).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(inner, y)
    return lgb.LGBMClassifier(**PARAMS).fit(X, y), iso


def best_threshold(p, y):
    grid = np.unique(np.quantile(p, np.linspace(0.5, 0.999, 400)))
    scores = [fbeta_score(y, p >= t, beta=2, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def metrics(y, alarm, score=None):
    m = {"f2": fbeta_score(y, alarm, beta=2, zero_division=0), "recall": recall_score(y, alarm, zero_division=0),
         "precision": precision_score(y, alarm, zero_division=0), "alarms": int(alarm.sum()),
         "caught": int((alarm & (y == 1)).sum()), "missed": int((~alarm & (y == 1)).sum())}
    if score is not None:
        m["pr_auc"] = average_precision_score(y, score)
    return {k: round(float(v), 4) if isinstance(v, float) else v for k, v in m.items()}


def main() -> None:
    X, y, risk = dataset()
    print(f"events {len(y)}, high risk {int(y.sum())}")
    oof = np.zeros(len(y))
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)):
        model, iso = fit_calibrated(X[tr], y[tr], seed=k)
        oof[te] = iso.predict(model.predict_proba(X[te])[:, 1])
    thr = best_threshold(oof, y)
    bridge = metrics(y, oof >= thr, oof)
    bridge["brier"] = round(float(brier_score_loss(y, oof)), 4)
    physics = metrics(y, risk >= -6.0, risk)
    phys_thr = best_threshold(risk, y)
    physics_tuned = metrics(y, risk >= phys_thr, risk)
    model, iso = fit_calibrated(X, y, seed=99)
    OUT.mkdir(parents=True, exist_ok=True)
    version = "bridge-lightgbm-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    model.booster_.save_model(str(OUT / "model.txt"))
    summary = {
        "version": version, "trained_utc": datetime.now(timezone.utc).isoformat(), "features": FEATURES,
        "threshold": thr, "events": int(len(y)), "high_risk": int(y.sum()),
        "calibration": {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()},
        "cv": "5-fold stratified CV over events (one row per event), isotonic calibration on inner out-of-fold scores",
        "bridge_oof": bridge, "physics_rule_pc_ge_1e-6": physics,
        "physics_rule_tuned": {**physics_tuned, "threshold_log10_pc": phys_thr},
        "wins_on_f2": bridge["f2"] > physics["f2"], "wins_on_recall": bridge["recall"] > physics["recall"],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "calibration"}, indent=2))


if __name__ == "__main__":
    main()
