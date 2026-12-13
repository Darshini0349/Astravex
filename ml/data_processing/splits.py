"""Leakage-safe evaluation splits for event-level models.

* **S1 official** -- ESA competition split: eligible train-file events -> ``train``; test-file events -> ``test``.
* **S2 grouped CV** -- repeated StratifiedGroupKFold on all eligible events (train + test files pooled). Groups are
  *probable same-chaser clusters* so the same debris object never sits on both sides of a fold. Stratified on a
  3-level label (high risk / low above floor / at floor) to keep rare high-risk events in every fold.
* **S3 leave-mission-out** -- GroupKFold on ``mission_id``: generalisation to an unseen ESA spacecraft.
* **S4 chronological** -- expanding window on events with *validated* inferred dates (see ``dating.py``): for test
  year Y, train on dated events with TCA < Jan 1 of Y minus an embargo, test on dated events in Y.

Event identity across files is the raw-dump ``event_id`` (``event_key``), established by ``linkage.py``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from ml.config import ChaserGroupTolerance, SplitsConfig

STRAT_HIGH, STRAT_LOW, STRAT_FLOOR = 2, 1, 0


def chaser_groups(first_cdm: pd.DataFrame, tol: ChaserGroupTolerance) -> pd.Series:
    """Union-find clusters of events (same mission) whose chaser orbit (sma, inc, ecc) at the first CDM agrees
    within ``tol``. Over-grouping (e.g. constellation shells) is acceptable: it only makes CV more conservative.

    ``first_cdm`` is indexed by event key with columns mission_id, c_j2k_sma, c_j2k_inc, c_j2k_ecc.
    Events with missing chaser elements form singleton groups. Returns group id per event (int, 0..n_groups-1).
    """
    parent = {k: k for k in first_cdm.index}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    ok = first_cdm.dropna(subset=["c_j2k_sma", "c_j2k_inc", "c_j2k_ecc"])
    for _, g in ok.sort_values(["mission_id", "c_j2k_sma"]).groupby("mission_id", sort=False):
        keys = g.index.to_numpy()
        a, i, e = (g[c].to_numpy() for c in ("c_j2k_sma", "c_j2k_inc", "c_j2k_ecc"))
        for k in range(len(keys)):
            j = k + 1
            while j < len(keys) and a[j] - a[k] <= tol.sma_km:
                if abs(i[j] - i[k]) <= tol.inc_deg and abs(e[j] - e[k]) <= tol.ecc:
                    rk, rj = find(keys[k]), find(keys[j])
                    if rk != rj:
                        parent[rj] = rk
                j += 1
    roots = pd.Series({k: find(k) for k in first_cdm.index})
    return pd.Series(pd.factorize(roots)[0], index=roots.index, name="chaser_group")


def stratification_label(final_high_risk: pd.Series, final_at_floor: pd.Series) -> pd.Series:
    lab = np.where(final_high_risk, STRAT_HIGH, np.where(final_at_floor, STRAT_FLOOR, STRAT_LOW))
    return pd.Series(lab, index=final_high_risk.index, name="strat")


def build_splits(events: pd.DataFrame, cfg: SplitsConfig) -> pd.DataFrame:
    """Assign every event to S1-S4. Ineligible events get <NA> everywhere (never used for training/evaluation).

    ``events`` must be indexed by event_key and contain: source, eligible, mission_id, chaser_group,
    y_high_risk, y_at_floor, tca_est, date_accepted.
    """
    out = pd.DataFrame(index=events.index)
    el = events[events["eligible"]]

    s1 = pd.Series(pd.NA, index=events.index, dtype="string")
    s1.loc[el.index] = np.where(el["source"] == "test", "test", "train")
    out["s1"] = s1

    strat = stratification_label(el["y_high_risk"], el["y_at_floor"])
    for r in range(cfg.s2_n_repeats):
        sgkf = StratifiedGroupKFold(n_splits=cfg.s2_n_folds, shuffle=True, random_state=cfg.seed + r)
        fold = pd.Series(pd.NA, index=events.index, dtype="Int64")
        for f, (_, test_idx) in enumerate(sgkf.split(el.index, strat, groups=el["chaser_group"])):
            fold.loc[el.index[test_idx]] = f
        out[f"s2_r{r}"] = fold

    s3 = pd.Series(pd.NA, index=events.index, dtype="Int64")
    for f, (_, test_idx) in enumerate(GroupKFold(n_splits=cfg.s3_n_folds).split(el.index, groups=el["mission_id"])):
        s3.loc[el.index[test_idx]] = f
    out["s3_fold"] = s3

    dated = el[el["date_accepted"]]
    s4 = pd.Series(pd.NA, index=events.index, dtype="Int64")
    s4.loc[dated.index] = dated["tca_est"].dt.year.astype("int64")
    out["s4_year"] = s4
    return out


def s4_partition(events: pd.DataFrame, splits: pd.DataFrame, test_year: int, embargo_days: int) -> tuple[pd.Index, pd.Index]:
    """Train/test event keys for one expanding-window step of S4 (train strictly before the embargo)."""
    year_start = pd.Timestamp(f"{test_year}-01-01")
    dated = splits["s4_year"].notna()
    tca = events.loc[dated, "tca_est"]
    train = tca.index[tca < year_start - pd.Timedelta(days=embargo_days)]
    test = splits.index[dated & (splits["s4_year"] == test_year)]
    return train, test
