"""Splits, chaser grouping and dating (synthetic data unless marked realdata)."""
import numpy as np
import pandas as pd
import pytest

from ml.config import ChaserGroupTolerance, DatingConfig, SplitsConfig, load_config
from ml.data_processing.dating import SpaceWeatherHistory, date_events
from ml.data_processing.splits import build_splits, chaser_groups, s4_partition

TOL = ChaserGroupTolerance(sma_km=0.05, inc_deg=0.001, ecc=1e-5)


def test_chaser_groups_chain_within_mission_only():
    first = pd.DataFrame({
        "mission_id": [1, 1, 1, 2, 1],
        "c_j2k_sma": [7000.00, 7000.04, 7000.08, 7000.00, np.nan],
        "c_j2k_inc": [98.0, 98.0005, 98.0009, 98.0, 98.0],
        "c_j2k_ecc": [1e-3, 1e-3, 1e-3, 1e-3, 1e-3],
    }, index=[10, 11, 12, 13, 14])
    g = chaser_groups(first, TOL)
    assert g[10] == g[11] == g[12]          # chained through 11
    assert g[13] != g[10]                   # different mission
    assert g[14] not in set(g.drop(14))     # missing elements -> singleton


def _toy_event_table(n=200, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.Index(range(n), name="event_key")
    hr = rng.random(n) < 0.1
    return pd.DataFrame({
        "source": np.where(rng.random(n) < 0.2, "test", "train"),
        "eligible": rng.random(n) < 0.9,
        "mission_id": rng.integers(1, 8, n),
        "chaser_group": rng.integers(0, 60, n),
        "y_high_risk": hr,
        "y_at_floor": ~hr & (rng.random(n) < 0.7),
        "tca_est": pd.Timestamp("2015-01-01") + pd.to_timedelta(rng.integers(0, 4 * 365, n), unit="D"),
        "date_accepted": rng.random(n) < 0.8,
    }, index=idx)


SCFG = SplitsConfig(seed=42, s2_n_folds=5, s2_n_repeats=3, s3_n_folds=3, s4_test_years=[2017, 2018],
                    s4_embargo_days=3, chaser_group_tolerance=TOL)


def test_build_splits_invariants():
    ev = _toy_event_table()
    sp = build_splits(ev, SCFG)
    inel = ~ev["eligible"]
    assert sp.loc[inel].isna().all().all()                      # ineligible events never used
    el = ev[ev["eligible"]]
    assert (sp.loc[el.index, "s1"] == np.where(el["source"] == "test", "test", "train")).all()
    for r in range(SCFG.s2_n_repeats):
        folds = sp.loc[el.index, f"s2_r{r}"]
        assert folds.notna().all() and set(folds) == set(range(SCFG.s2_n_folds))
        assert (el.assign(f=folds).groupby("chaser_group")["f"].nunique() == 1).all()  # groups never split
    assert (el.assign(f=sp.loc[el.index, "s3_fold"]).groupby("mission_id")["f"].nunique() == 1).all()


def test_s4_partition_respects_embargo_and_dating():
    ev = _toy_event_table()
    sp = build_splits(ev, SCFG)
    tr, te = s4_partition(ev, sp, 2017, SCFG.s4_embargo_days)
    assert (ev.loc[tr, "tca_est"] < pd.Timestamp("2016-12-29")).all()
    assert (ev.loc[te, "tca_est"].dt.year == 2017).all()
    assert ev.loc[tr.union(te), "date_accepted"].all() and ev.loc[tr.union(te), "eligible"].all()
    assert not set(tr) & set(te)


def _synthetic_history(n_days=400, seed=3):
    rng = np.random.default_rng(seed)
    return SpaceWeatherHistory(day0=pd.Timestamp("2016-01-01"), ssn=rng.integers(0, 150, n_days).astype(float),
                               ap=rng.integers(0, 40, n_days).astype(float),
                               f10=rng.uniform(70, 150, n_days).round(1), f10_last81=rng.uniform(70, 150, n_days))


DCFG = DatingConfig(window_start="2016-01-01", window_end="2017-02-01", f10_tolerance=1.5, min_score=0.8,
                    max_tca_span_days=1)


def test_dating_recovers_known_tca_and_rejects_scrambled_event():
    hist = _synthetic_history()
    true_tca = 200.4  # days after day0
    ttca = np.array([6.8, 6.3, 5.9, 5.1, 4.2, 3.3, 2.6, 1.4, 0.3])
    day = np.floor(true_tca - ttca).astype(int)
    good = pd.DataFrame({"event_id": 1, "time_to_tca": ttca, "SSN": hist.ssn[day], "AP": hist.ap[day],
                         "F10": hist.f10[day] + 0.4})
    scrambled = good.assign(event_id=2, SSN=np.random.default_rng(0).permutation(hist.ssn[day]) + 1000)
    out = date_events(pd.concat([good, scrambled], ignore_index=True), hist, DCFG)
    est = (out.loc[1, "tca_est"] - hist.day0) / pd.Timedelta(days=1)
    assert out.loc[1, "date_accepted"] and abs(est - true_tca) < 1.0 and out.loc[1, "dating_score"] == 1.0
    assert not out.loc[2, "date_accepted"]


cfg = load_config()


@pytest.mark.realdata
@pytest.mark.skipif(not (cfg.model_ready_dir / "splits.parquet").exists(), reason="model-ready data not built")
def test_model_ready_tables():
    D = cfg.model_ready_dir
    ev, sp, fe = (pd.read_parquet(D / f) for f in ("events.parquet", "splits.parquet", "features.parquet"))
    el = ev[ev["eligible"]]
    assert len(ev) == 15_321 and len(el) == 10_460 and int(el["y_high_risk"].sum()) == 216
    assert sp["s1"].value_counts().to_dict() == {"train": 8_293, "test": 2_167}
    assert set(fe.index) == set(ev.index[ev["has_input"]])
    assert not [c for c in fe.columns if "mission" in c or c.startswith("y_") or "tca_est" in c]
    for r in range(cfg.splits.s2_n_repeats):
        assert (el.join(sp[f"s2_r{r}"]).groupby("chaser_group")[f"s2_r{r}"].nunique() == 1).all()
