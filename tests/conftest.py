"""Shared fixtures.

SYNTHETIC DATA NOTICE: the frames built here are hand-made toy CDM tables used ONLY to test software logic
(ordering checks, cutoff handling, leakage guards). They are never used for training or evaluation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.config import ProblemConfig
from ml.data_processing.schema import EXPECTED_COLUMNS


def make_cdm_frame(events: dict[int, list[tuple[float, float]]], mission_id: int = 1) -> pd.DataFrame:
    """Build a schema-complete synthetic CDM table from {event_id: [(time_to_tca, risk), ...]} (file order kept)."""
    rows = []
    for eid, cdms in events.items():
        for ttca, risk in cdms:
            row = {c: np.nan for c in EXPECTED_COLUMNS}
            row.update(event_id=eid, mission_id=mission_id, time_to_tca=ttca, risk=risk,
                       max_risk_estimate=risk + 0.5, c_object_type="DEBRIS")
            rows.append(row)
    df = pd.DataFrame(rows, columns=list(EXPECTED_COLUMNS))
    return df.astype({"event_id": "int64", "mission_id": "int64", "c_object_type": "string"})


@pytest.fixture
def problem() -> ProblemConfig:
    return ProblemConfig(cutoff_days=2.0, final_cdm_max_time_to_tca_days=1.0, high_risk_log10_threshold=-6.0,
                         risk_floor_log10=-30.0, competition_clip_value=-6.001)


@pytest.fixture
def toy_events() -> pd.DataFrame:
    return make_cdm_frame({
        # eligible, final high risk (exactly at threshold -> inclusive), class changes after cutoff
        10: [(5.0, -8.0), (3.0, -7.0), (2.0, -6.5), (1.5, -6.2), (0.5, -6.0)],
        # eligible, final at floor
        11: [(6.0, -5.0), (2.5, -5.5), (0.2, -30.0)],
        # not eligible: no CDM at >= 2 days
        12: [(1.9, -4.0), (0.3, -4.5)],
        # not eligible: final CDM issued >= 1 day before TCA; its final CDM is >= cutoff and must NOT be an input
        13: [(4.0, -9.0), (2.2, -7.0)],
        # eligible, final CDM after TCA (negative time_to_tca is valid)
        14: [(3.0, -5.9), (-0.1, -5.8)],
    })
