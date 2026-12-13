"""Checks against the real ESA data (skipped if it has not been downloaded + ingested).

Expected numbers come from external documentation, not from our own pipeline:
* row/event counts: https://kelvins.esa.int/collision-avoidance-challenge/data/
* 15,321 events / 199,082 CDMs, 515 events with final risk >= -6, 10,460 eligible events, 150 high-risk test events:
  Uriot et al., "Spacecraft collision avoidance challenge: design and results of a machine learning competition",
  Astrodynamics 6:121-140 (online 7 April 2021), doi:10.1007/s42064-021-0101-5.
"""
import pytest

from ml.config import load_config
from ml.data_processing.events import check_event_structure, summarise_events

cfg = load_config()
pytestmark = [
    pytest.mark.realdata,
    pytest.mark.skipif(not (cfg.esa_processed_dir / "raw_2015_2019.parquet").exists(),
                       reason="ESA data not ingested; run download + ingest first"),
]


@pytest.fixture(scope="module")
def tables():
    from ml.data_processing.ingest import TABLES, load_table
    return {n: load_table(n) for n in TABLES}


@pytest.mark.parametrize("name,rows,events", [
    ("train", 162_634, 13_154), ("test", 24_484, 2_167), ("test_private", 2_167, 2_167), ("raw_2015_2019", 199_082, 15_321),
])
def test_documented_counts(tables, name, rows, events):
    df = tables[name]
    assert len(df) == rows and df["event_id"].nunique() == events


def test_ordering_and_cutoff_in_official_split(tables):
    for name in ("train", "test", "raw_2015_2019"):
        check_event_structure(tables[name])
    assert tables["test"]["time_to_tca"].min() >= cfg.problem.cutoff_days
    assert tables["test_private"]["time_to_tca"].max() < cfg.problem.final_cdm_max_time_to_tca_days


def test_paper_class_counts_reproduced(tables):
    ev_raw = summarise_events(tables["raw_2015_2019"], cfg.problem)
    assert (ev_raw["final_risk"] >= -6).sum() == 515
    assert ev_raw["eligible"].sum() == 10_460
    ev_test = summarise_events(tables["test"], cfg.problem, final_df=tables["test_private"], final_risk_col="true_risk")
    assert ev_test["final_high_risk"].sum() == 150 and ev_test["eligible"].all()


def test_risk_floor_is_minus_30(tables):
    assert tables["raw_2015_2019"]["risk"].min() == -30.0
