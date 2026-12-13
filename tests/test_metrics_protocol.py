"""Metrics and experiment protocol (synthetic unless marked realdata)."""
import numpy as np
import pandas as pd
import pytest

from ml.baselines.models import LRPScore, ModelSpec, signed_log
from ml.config import load_config
from ml.evaluation.metrics import (
    classification_metrics,
    cluster_bootstrap_diff,
    competition_loss,
    fbeta_from_confusion,
    regression_metrics,
)
from ml.evaluation.protocol import (
    best_threshold,
    fit_predict_classifier,
    iter_folds,
    regression_inverse,
    regression_target,
)


def test_classification_metrics_hand_computed():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0], bool)
    yhat = np.array([1, 1, 0, 1, 0, 0, 0, 0], bool)
    m = classification_metrics(y, yhat)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 4)
    p, r = 2 / 3, 2 / 3
    assert m["f2"] == pytest.approx(5 * p * r / (4 * p + r))


def test_fbeta_zero_when_no_true_positive():
    assert fbeta_from_confusion({"tp": 0, "fp": 3, "fn": 2, "tn": 5}, 2.0) == 0.0


def test_regression_metrics_use_clipped_scale():
    y = np.array([-30.0, -5.0, -20.0])
    yhat = np.array([-12.0, -6.0, -30.0])
    m = regression_metrics(y, yhat, clip=-10.0)
    assert m["mae_clip"] == pytest.approx((0 + 1 + 0) / 3)  # -30 vs -12 both clip to -10
    assert m["mae_high_risk"] == pytest.approx(1.0)


def test_competition_loss_clips_low_predictions():
    y = np.array([-5.0, -4.0, -30.0, -7.0])
    yhat = np.array([-5.5, -20.0, -30.0, -5.0])  # second prediction clipped to -6.001
    c = competition_loss(y, yhat)
    assert c["mse_hr"] == pytest.approx(((-5.0 + 5.5) ** 2 + (-4.0 + 6.001) ** 2) / 2)
    p, r = 1 / 2, 1 / 2  # predicted high: events 0 and 3; true high: 0 and 1
    assert c["f2_regression"] == pytest.approx(5 * p * r / (4 * p + r))


def test_cluster_bootstrap_identical_models_have_zero_difference():
    rng = np.random.default_rng(0)
    y = rng.random(200) < 0.2
    hard = rng.random(200) < 0.3
    f = lambda y_high, hard: fbeta_from_confusion(  # noqa: E731
        {"tp": int((y_high & hard).sum()), "fp": int((~y_high & hard).sum()), "fn": int((y_high & ~hard).sum()), "tn": 0}, 2.0)
    res = cluster_bootstrap_diff(f, {"y_high": y, "hard": hard}, {"y_high": y, "hard": hard},
                                 rng.integers(0, 40, 200), n_boot=200, seed=1)
    assert res == {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}


def test_best_threshold_maximises_f2():
    y = np.array([0, 0, 1, 1, 0, 1], bool)
    p = np.array([0.1, 0.2, 0.3, 0.8, 0.85, 0.9])
    t = best_threshold(y, p)
    assert t == pytest.approx(0.3)  # catches all 3 positives with 2 false alarms -> best F2 here


def test_delta_target_round_trip():
    y, latest = np.array([-30.0, -5.0, -8.0]), np.array([-7.0, -4.0, -30.0])
    t = regression_target(y, latest, "delta", -10.0)
    assert np.allclose(regression_inverse(t, latest, "delta", -10.0), np.maximum(y, -10.0))


def test_l1_objective_predicts_median_of_bimodal_outcome():
    """Why the exploratory `_l1` variants exist: with outcomes 65% at -5 and 35% at -10, squared error predicts the
    mean (-6.75, below the -6 threshold) while absolute error predicts the median (-5, above it)."""
    from ml.baselines.models import regressor_specs
    from ml.evaluation.protocol import fit_predict_regressor

    lgbm = [s for s in regressor_specs({"random_forest": {"n_estimators": 5, "min_samples_leaf": 1,
                                                          "max_features": 1.0, "n_jobs": 1},
                                        "lightgbm": {"n_estimators": 50, "verbose": -1}}, 0) if s.name == "lightgbm"][0]
    y = np.r_[np.full(65, -5.0), np.full(35, -10.0)]
    X = pd.DataFrame({"last_risk": np.full(100, -5.5)})  # identical inputs: the model can only learn a constant
    l2 = fit_predict_regressor(lgbm, X, y, X.iloc[:1], "clip", -10.0)[0]
    l1 = fit_predict_regressor(lgbm, X, y, X.iloc[:1], "clip_l1", -10.0)[0]
    assert l2 == pytest.approx(-6.75, abs=0.05) and l1 == pytest.approx(-5.0, abs=0.05)


def test_signed_log_is_monotone_and_odd():
    x = np.array([-1e40, -10.0, 0.0, 10.0, 1e40])
    s = signed_log(x)
    assert np.all(np.diff(s) > 0) and np.allclose(s, -signed_log(-x))


def test_calibrated_classifier_uses_only_training_labels():
    """The protocol never receives test labels; probabilities are calibrated and the threshold is in [0, 1]."""
    rng = np.random.default_rng(0)
    n = 600
    X = pd.DataFrame({"last_risk": rng.normal(-8, 3, n)})
    y = (X["last_risk"] + rng.normal(0, 1.5, n) >= -6).to_numpy().astype(int)
    spec = ModelSpec("lrp_calibrated", "classification", LRPScore)
    out = fit_predict_classifier(spec, X.iloc[:400], y[:400], rng.integers(0, 100, 400), X.iloc[400:],
                                 {"inner_folds": 3, "calibration": "isotonic"}, 0, -6.0)
    assert ((out["proba"] >= 0) & (out["proba"] <= 1)).all() and 0 <= out["threshold"] <= 1
    assert np.array_equal(out["hard"], out["proba"] >= out["threshold"])


cfg = load_config()
needs_data = pytest.mark.skipif(not (cfg.model_ready_dir / "splits.parquet").exists(), reason="model-ready data not built")


@pytest.mark.realdata
@needs_data
def test_competition_loss_reproduces_published_lrp_score():
    """Uriot et al. (2021) report L = 0.694 for the Latest Risk Prediction baseline on the official test set."""
    ev = pd.read_parquet(cfg.model_ready_dir / "events.parquet")
    sp = pd.read_parquet(cfg.model_ready_dir / "splits.parquet")
    te = ev[sp["s1"] == "test"]
    loss = competition_loss(te["y_log10_pc"].to_numpy(), te["latest_input_risk"].to_numpy())["competition_loss"]
    assert round(loss, 3) == 0.694


@pytest.mark.realdata
@needs_data
def test_outer_folds_partition_eligible_events():
    ev = pd.read_parquet(cfg.model_ready_dir / "events.parquet")
    sp = pd.read_parquet(cfg.model_ready_dir / "splits.parquet")
    el = set(ev.index[ev["eligible"]])
    folds = list(iter_folds(ev, sp, ["S1", "S2", "S3"], 2, [], 3))
    for f in folds:
        assert not set(f.train) & set(f.test) and set(f.train) | set(f.test) <= el
    for split, repeat in (("S2", 0), ("S2", 1), ("S3", 0)):
        tests = [set(f.test) for f in folds if f.split == split and f.repeat == repeat]
        assert set().union(*tests) == el and sum(map(len, tests)) == len(el)
