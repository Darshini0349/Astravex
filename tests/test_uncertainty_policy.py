"""Phase 5: conformal intervals, OOD check, decision policy, explanations and the model package.

SYNTHETIC DATA NOTICE: the frames built here are random toy data used ONLY to test software logic.
"""
import numpy as np
import pandas as pd
import pytest

from ml.decision_policy.ood import RangeOOD
from ml.decision_policy.policy import MANOEUVRE, NO_MANOEUVRE, REVIEW, PolicyConfig, policy_summary, recommend
from ml.evaluation.metrics import expected_calibration_error, interval_metrics
from ml.explainability.conformal import CQRegressor, conformal_quantile
from ml.serving.package import ModelPackage, fit_package, load_package

LGBM_SMALL = {"n_estimators": 40, "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 10, "verbose": -1,
              "n_jobs": 1}
MODEL_PARAMS = {"logistic_regression": {"C": 0.1, "max_iter": 200},
                "random_forest": {"n_estimators": 10, "min_samples_leaf": 3, "max_features": "sqrt", "n_jobs": 1},
                "lightgbm": LGBM_SMALL}


def test_conformal_quantile_rank():
    scores = np.arange(1, 101, dtype=float)
    assert conformal_quantile(scores, 0.1) == 91.0  # ceil(101 * 0.9) = 91st smallest
    assert conformal_quantile(scores[:5], 0.1) == float("inf")  # too few scores for a finite quantile


def _hetero(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2, 2, n)
    y = np.minimum(-6 + 1.5 * x + rng.normal(0, 0.3 + 0.6 * np.abs(x), n), 0.0)
    return pd.DataFrame({"x": x, "noise": rng.normal(size=n)}), y, rng.integers(0, 400, n)


def test_cqr_reaches_nominal_coverage_on_exchangeable_data():
    X, y, g = _hetero(3000, 0)
    Xt, yt, _ = _hetero(3000, 1)
    reg = CQRegressor(LGBM_SMALL, alpha=0.1, clip=-30.0, target="clip", n_folds=5, seed=0).fit(X, y, np.zeros(3000), g)
    out = reg.predict(Xt, np.zeros(3000))
    cov = interval_metrics(yt, out["lower"], out["upper"], clip=-30.0)["coverage"]
    assert 0.86 <= cov <= 0.95
    assert (out["lower"] <= out["point"]).all() and (out["point"] <= out["upper"]).all()
    assert (out["upper"] <= 0).all()  # log10 Pc support


def test_mondrian_bins_follow_latest_risk():
    reg = CQRegressor(LGBM_SMALL, clip=-10.0, mondrian_edges=[-8.0, -6.0, -4.0])
    latest = np.array([-30, -10, -9, -8, -7, -6, -5, -4, -2], dtype=float)
    assert reg.bins(latest).tolist() == [0, 0, 1, 2, 2, 3, 3, 4, 4]


def test_small_risk_bins_pool_with_their_neighbours():
    reg = CQRegressor(LGBM_SMALL, mondrian_edges=[-8.0, -6.0, -4.0], min_bin_size=50)
    assert reg._group_risk_bins({0: 9000, 1: 559, 2: 844, 3: 442, 4: 44}) == [[1], [2], [3, 4]]
    assert reg._group_risk_bins({1: 10, 2: 45, 4: 60}) == [[1, 2], [3, 4]]
    assert reg._group_risk_bins({1: 5, 4: 3}) == [[1, 2, 3, 4]]
    # end to end: a thin top bin takes the q of its pooled group, not the floor-dominated global q
    X, y, g = _hetero(3000, 0)
    idx = np.arange(3000)
    latest = np.where(idx < 30, -3.0, np.where(idx < 1500, -5.0, -30.0))
    reg.fit(X, y, latest, g)
    assert reg.bin_counts_ == {0: 1500, 3: 1470, 4: 30}
    assert reg.bin_groups_ == [[0], [1, 2, 3, 4]] and reg.q_bins_[4] == reg.q_bins_[3]


def test_policy_three_way_and_escalations():
    lower = np.array([-5.0, -9.0, -8.0, -9.0, -5.5])
    upper = np.array([-3.0, -7.0, -4.0, -7.0, -4.0])
    ood = np.array([False, False, False, True, True])
    alarm = np.array([False, True, False, False, False])
    rec, why = recommend(lower, upper, cfg=PolicyConfig(-6.0, False, False))
    assert rec.tolist() == [MANOEUVRE, NO_MANOEUVRE, REVIEW, NO_MANOEUVRE, MANOEUVRE]
    rec, why = recommend(lower, upper, ood, alarm, PolicyConfig(-6.0, True, True))
    assert rec.tolist() == [MANOEUVRE, REVIEW, REVIEW, REVIEW, REVIEW]
    assert "classifier" in why[1] and "distribution" in why[3]
    with pytest.raises(ValueError):
        recommend([-3.0], [-5.0])


def test_policy_summary_counts_dangerous_misses():
    rec = np.array([MANOEUVRE, REVIEW, NO_MANOEUVRE, NO_MANOEUVRE, MANOEUVRE])
    y = np.array([True, True, True, False, False])
    s = policy_summary(rec, y)
    assert (s["n_manoeuvre"], s["n_review"], s["n_no_manoeuvre"]) == (2, 1, 2)
    assert s["missed_high_risk"] == 1 and s["false_manoeuvres"] == 1 and s["manoeuvre_precision"] == 0.5


def test_range_ood_flags_with_reasons():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=1000), "b": rng.normal(size=1000)})
    ood = RangeOOD(["a", "b"], (0.01, 0.99), max_missing_fraction=0.6).fit(X)
    new = pd.DataFrame({"a": [0.0, 50.0, np.nan], "b": [0.0, 0.0, np.nan]})
    flag, reasons = ood.check(new)
    assert flag.tolist() == [False, True, True]
    assert "a = 50" in reasons[1][0] and "missing" in reasons[2][0]


def test_expected_calibration_error_small_when_calibrated():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 20000)
    y = rng.uniform(0, 1, 20000) < p
    assert expected_calibration_error(y, p) < 0.02
    assert expected_calibration_error(y, np.clip(p + 0.3, 0, 1)) > 0.15


def _toy_features(n, seed):
    rng = np.random.default_rng(seed)
    last = rng.uniform(-30, -2, n)
    X = pd.DataFrame({"last_risk": last, "f1": rng.normal(size=n), "f2": rng.normal(size=n)})
    y = np.where(rng.uniform(size=n) < 0.7, np.clip(last + rng.normal(0, 1, n), -30, 0), -30.0)
    return X, y, (y >= -6).astype(int), rng.integers(0, 300, n)


def _ucfg():
    return {"seed": 0, "classifier": {"model": "lightgbm", "inner_folds": 3, "calibration": "isotonic"},
            "regression": {"clip": -10.0, "target": "delta", "alpha": 0.1, "calibration_folds": 3,
                           "mondrian_edges": [-8.0, -6.0, -4.0], "min_bin_size": 30, "lightgbm": LGBM_SMALL},
            "ood": {"features": ["last_risk", "f1"], "quantiles": [0.001, 0.999], "max_missing_fraction": 0.6},
            "policy": {"manoeuvre_threshold_log10": -6.0, "escalate_on_ood": True,
                       "escalate_on_classifier_alarm": True}}


def test_model_package_predicts_explains_and_round_trips(tmp_path):
    X, y, yc, g = _toy_features(1500, 0)
    pkg = fit_package(X, y, yc, g, _ucfg(), MODEL_PARAMS, -6.0, version="test-pkg")
    Xn = X.iloc[:20].drop(columns=["f2"])  # API inputs may lack columns: they become NaN
    out = pkg.predict(Xn)
    assert set(out["recommendation"]) <= {MANOEUVRE, REVIEW, NO_MANOEUVRE}
    assert ((out["p_high_risk"] >= 0) & (out["p_high_risk"] <= 1)).all()
    assert (out["interval_low"] <= out["interval_high"]).all()
    ex = pkg.explain(Xn, top_k=2)
    assert len(ex) == 20 and len(ex[0]["contributions"]) == 2
    assert ex[0]["contributions"][0]["feature"] in X.columns
    pkg.save(tmp_path)
    loaded = load_package(root=tmp_path)
    assert isinstance(loaded, ModelPackage) and loaded.version == "test-pkg"
    pd.testing.assert_frame_equal(loaded.predict(Xn), out)


def test_load_package_without_saved_model_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_package(root=tmp_path)
