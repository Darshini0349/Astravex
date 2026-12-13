"""Feature builder correctness and leakage guarantees (synthetic toy data unless marked realdata)."""
import numpy as np
import pandas as pd
import pytest

from ml.config import FeaturesConfig, load_config
from ml.data_processing.events import input_mask
from ml.feature_engineering.event_features import build_event_features
from tests.conftest import make_cdm_frame

FCFG = FeaturesConfig(diluted_mahalanobis_threshold=0.01)


def _features(df, problem):
    return build_event_features(df.loc[input_mask(df, problem.cutoff_days)], problem, FCFG)


def _forbidden_rows(df, problem):
    """Rows a model must never see, defined independently of `input_mask` (so a bug there cannot hide):
    CDMs issued < cutoff before TCA, and the final (last) CDM of every event."""
    final = df.index.isin(df.groupby("event_id", sort=False).tail(1).index)
    return (df["time_to_tca"] < problem.cutoff_days).to_numpy() | final


def _poison_non_inputs(df, problem, seed=0):
    """Overwrite every forbidden row with extreme random values."""
    out = df.copy()
    bad = _forbidden_rows(df, problem)
    rng = np.random.default_rng(seed)
    num = [c for c in out.columns if c not in ("event_id", "mission_id", "c_object_type", "time_to_tca", "source_row")]
    out.loc[bad, num] = rng.normal(0, 1e6, size=(int(bad.sum()), len(num)))
    out.loc[bad, "c_object_type"] = "PAYLOAD"
    return out


def test_features_ignore_everything_after_cutoff(toy_events, problem):
    before = _features(toy_events, problem)
    after = _features(_poison_non_inputs(toy_events, problem), problem)
    pd.testing.assert_frame_equal(before, after)


def test_builder_rejects_post_cutoff_rows(toy_events, problem):
    with pytest.raises(ValueError, match="cutoff"):
        build_event_features(toy_events, problem, FCFG)


def test_history_aggregates(toy_events, problem):
    f = _features(toy_events, problem)
    # event 10 inputs: (5.0,-8.0), (3.0,-7.0), (2.0,-6.5)
    assert f.loc[10, "seq_n_input_cdms"] == 3
    assert f.loc[10, "hist_risk_first"] == -8.0 and f.loc[10, "hist_risk_last"] == -6.5
    assert f.loc[10, "hist_risk_delta"] == pytest.approx(1.5)
    assert f.loc[10, "hist_risk_delta_prev"] == pytest.approx(0.5)
    t, y = np.array([-5.0, -3.0, -2.0]), np.array([-8.0, -7.0, -6.5])
    assert f.loc[10, "hist_risk_slope"] == pytest.approx(np.polyfit(t, y, 1)[0])
    assert f.loc[10, "seq_input_span_days"] == pytest.approx(3.0)
    assert f.loc[10, "last_time_to_tca"] == 2.0
    # event 11 inputs: (6.0,-5.0), (2.5,-5.5) -> both above threshold
    assert f.loc[11, "hist_risk_frac_high"] == 1.0 and f.loc[11, "phys_risk_above_threshold"] == 1.0
    # event 12 has no input CDM -> no feature row; event 13 keeps only its first CDM
    assert 12 not in f.index
    assert f.loc[13, "seq_n_input_cdms"] == 1 and np.isnan(f.loc[13, "hist_risk_std"])
    assert np.isnan(f.loc[13, "hist_risk_slope"]) and np.isnan(f.loc[13, "seq_mean_gap_days"])


def test_last_cdm_snapshot_keeps_missing_values(problem):
    df = make_cdm_frame({1: [(4.0, -7.0), (3.0, -7.0), (0.5, -7.0)]})
    df.loc[0, "t_sigma_rdot"] = 0.5   # older CDM has a value...
    df.loc[1, "t_sigma_rdot"] = np.nan  # ...latest input CDM is missing it
    f = _features(df, problem)
    assert np.isnan(f.loc[1, "last_t_sigma_rdot"])  # NOT back-filled from the older CDM
    assert f.loc[1, "miss_t_velocity_cov"] == 1.0


def test_features_fit_float32(problem):
    """Tree libraries cast to float32: every feature must be NaN or finite within float32 range."""
    df = make_cdm_frame({1: [(4.0, -7.0), (3.0, -7.0), (0.5, -7.0)]})
    df[["t_position_covariance_det", "c_position_covariance_det"]] = 6.7e46  # real maximum seen in the ESA data
    f = _features(df, problem).to_numpy()
    finite = f[~np.isnan(f)]
    assert np.isfinite(finite).all() and (np.abs(finite) < np.finfo(np.float32).max).all()


def test_no_forbidden_inputs(toy_events, problem):
    cols = _features(toy_events, problem).columns
    assert not [c for c in cols if "mission" in c or "event_id" in c or "source_row" in c or c.startswith("y_")]


cfg = load_config()


@pytest.mark.realdata
@pytest.mark.skipif(not (cfg.esa_processed_dir / "raw_2015_2019.parquet").exists(), reason="ESA data not ingested")
def test_real_data_features_invariant_to_post_cutoff_cdms():
    raw = pd.read_parquet(cfg.esa_processed_dir / "raw_2015_2019.parquet")
    sample = raw[raw["event_id"].isin(raw["event_id"].drop_duplicates().sample(400, random_state=1))]
    before = _features(sample, cfg.problem)
    after = _features(_poison_non_inputs(sample, cfg.problem), cfg.problem)
    pd.testing.assert_frame_equal(before, after)
