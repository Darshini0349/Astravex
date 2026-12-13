"""Event bookkeeping and leakage guards (synthetic toy data, see conftest.py)."""
import pandas as pd
import pytest

from ml.data_processing.events import (
    EventStructureError,
    check_event_structure,
    final_cdms,
    input_mask,
    summarise_events,
)
from tests.conftest import make_cdm_frame


def test_structure_check_passes_on_ordered_events(toy_events):
    info = check_event_structure(toy_events)
    assert info["events"] == 5 and info["rows"] == len(toy_events)


def test_structure_check_rejects_non_contiguous_events():
    df = make_cdm_frame({1: [(3.0, -5.0)], 2: [(3.0, -5.0)]})
    df = pd.concat([df, make_cdm_frame({1: [(1.0, -5.0)]})], ignore_index=True)
    with pytest.raises(EventStructureError, match="contiguous"):
        check_event_structure(df)


def test_structure_check_rejects_unordered_time():
    with pytest.raises(EventStructureError, match="strictly decreasing"):
        check_event_structure(make_cdm_frame({1: [(1.0, -5.0), (3.0, -5.0)]}))
    with pytest.raises(EventStructureError, match="strictly decreasing"):  # ties are also rejected
        check_event_structure(make_cdm_frame({1: [(3.0, -5.0), (3.0, -6.0)]}))


def test_final_cdm_is_last_row(toy_events):
    fin = final_cdms(toy_events)
    assert fin.loc[10, "risk"] == -6.0 and fin.loc[11, "risk"] == -30.0 and fin.loc[14, "time_to_tca"] == -0.1


def test_inputs_respect_cutoff_and_never_include_final_cdm(toy_events):
    mask = input_mask(toy_events, cutoff_days=2.0)
    inputs = toy_events[mask]
    assert (inputs["time_to_tca"] >= 2.0).all()
    # event 13's final CDM (2.2 d) is before the cutoff but is the target -> must not be an input
    assert inputs.loc[inputs.event_id == 13, "time_to_tca"].tolist() == [4.0]
    # final CDMs never appear among inputs
    fin_rows = toy_events.groupby("event_id").tail(1).index
    assert not mask.loc[fin_rows].any()


def test_cutoff_boundary_is_inclusive(toy_events):
    inputs = toy_events[input_mask(toy_events, cutoff_days=2.0)]
    assert 2.0 in inputs.loc[inputs.event_id == 10, "time_to_tca"].tolist()


def test_summary_eligibility_and_labels(toy_events, problem):
    ev = summarise_events(toy_events, problem)
    assert ev.loc[[10, 11, 14], "eligible"].all()
    assert not ev.loc[12, "eligible"] and not ev.loc[12, "has_input"]
    assert not ev.loc[13, "eligible"] and not ev.loc[13, "final_within_window"]
    assert ev.loc[10, "final_high_risk"]  # -6.0 is inclusive
    assert not ev.loc[11, "final_high_risk"] and ev.loc[11, "final_at_floor"]
    assert ev.loc[10, "latest_input_risk"] == -6.5 and ev.loc[10, "n_input_cdms"] == 3
    assert ev.loc[10, "max_input_risk"] == -6.5


def test_summary_with_separate_final_table(problem):
    inputs = make_cdm_frame({0: [(5.0, -7.0), (2.5, -6.5)], 1: [(4.0, -30.0)]})
    final = make_cdm_frame({0: [(0.3, -5.5)], 1: [(0.1, -30.0)]}).rename(columns={"risk": "true_risk"})
    ev = summarise_events(inputs, problem, final_df=final, final_risk_col="true_risk")
    assert ev.loc[0, "final_risk"] == -5.5 and ev.loc[0, "final_high_risk"]
    assert ev.loc[0, "n_input_cdms"] == 2  # no row dropped: inputs table has no final CDM
    assert ev.loc[1, "eligible"]


def test_summary_rejects_missing_final(problem):
    inputs = make_cdm_frame({0: [(5.0, -7.0)], 1: [(4.0, -8.0)]})
    final = make_cdm_frame({0: [(0.3, -5.5)]}).rename(columns={"risk": "true_risk"})
    with pytest.raises(EventStructureError, match="no final CDM"):
        summarise_events(inputs, problem, final_df=final, final_risk_col="true_risk")
