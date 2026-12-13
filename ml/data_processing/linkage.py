"""Link events across ESA files (competition train/test vs raw 2015-2019 dump) by content fingerprint.

Event ids are anonymised *per file*, so ids cannot be compared across files. Instead we fingerprint each event
by its first CDM (identical in both files when the event is the same) using rounded values, because the files
were written with slightly different float formatting (differences at the ~1e-16 relative level).

This lets us verify provenance (are competition events a subset of the raw dump? do the private test labels
equal the raw final CDMs?) and prevents accidental train/test overlap if raw data is ever used for new splits.
"""
from __future__ import annotations

import pandas as pd

# column -> decimals used for rounding in the fingerprint
FINGERPRINT_COLUMNS: dict[str, int] = {
    "mission_id": 0,
    "time_to_tca": 8,
    "risk": 6,
    "miss_distance": 1,
    "relative_speed": 1,
    "t_j2k_sma": 4,
    "c_j2k_sma": 4,
}


def event_fingerprints(df: pd.DataFrame) -> pd.DataFrame:
    """One fingerprint row per event (first CDM, rounded), indexed by event_id."""
    first = df.groupby("event_id", sort=False).head(1).set_index("event_id")
    fp = pd.DataFrame(index=first.index)
    for col, dec in FINGERPRINT_COLUMNS.items():
        fp[col] = first[col].round(dec)
    return fp


def link_events(left: pd.DataFrame, right: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Match events of ``left`` to events of ``right`` by fingerprint.

    Returns (mapping with columns left_event_id/right_event_id, diagnostics). Fingerprints that are not unique
    within a file are excluded from matching and counted in the diagnostics instead of being guessed.
    """
    keys = list(FINGERPRINT_COLUMNS)
    lf = event_fingerprints(left).reset_index().rename(columns={"event_id": "left_event_id"})
    rf = event_fingerprints(right).reset_index().rename(columns={"event_id": "right_event_id"})
    l_dup = lf.duplicated(keys, keep=False)
    r_dup = rf.duplicated(keys, keep=False)
    mapping = lf[~l_dup].merge(rf[~r_dup], on=keys, how="inner")[["left_event_id", "right_event_id"]]
    diag = {
        "left_events": int(len(lf)),
        "right_events": int(len(rf)),
        "left_ambiguous_fingerprints": int(l_dup.sum()),
        "right_ambiguous_fingerprints": int(r_dup.sum()),
        "matched": int(len(mapping)),
        "left_unmatched": int(len(lf) - len(mapping)),
    }
    return mapping, diag
