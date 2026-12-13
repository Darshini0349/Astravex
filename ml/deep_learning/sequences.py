"""Padded input-CDM sequences for the Phase 4 sequence models.

Each event's input CDMs (``time_to_tca >= cutoff``, final CDM excluded; ``sequences.parquet`` from Phase 2) become a
right-padded array ``[T, F]`` plus its length. Step features:

* every numeric CDM column. Columns that are already logarithmic, bounded or in days stay linear (``_is_linear``);
  the rest (distances, covariances, sizes, ...) get the stateless heavy-tail transform ``signed_log``;
* ``gap_days``: time since the previous input CDM (0 for the first);
* chaser object type one-hot and three structural-missingness indicators, as in the event-level features.

Missing values stay NaN here. Centring and scaling are fitted on each training fold by the model (``model.py``),
never on the full data (methodology.md, leakage rule 3).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ml.baselines.models import signed_log
from ml.data_processing.schema import COLUMN_SPECS
from ml.feature_engineering.event_features import OBJECT_TYPES

NON_FEATURE_COLUMNS = ("event_key", "step", "source", "c_object_type")


def _is_linear(col: str) -> bool:
    """log10(Pc), angles, days and correlation coefficients are kept linear (resolution near -6 matters)."""
    spec = COLUMN_SPECS.get(col)
    if spec is None:
        return False
    return spec.unit in ("log10(Pc)", "deg", "day") or (spec.group == "covariance" and spec.unit == "-")


@dataclass
class SequenceStore:
    """Right-padded step features of every event that has at least one input CDM."""

    index: pd.Index            # event_key of each row
    values: np.ndarray         # float32 [n_events, T, F]; NaN = missing value or padding
    lengths: np.ndarray        # int64 [n_events]; number of valid steps (>= 1)
    latest_risk: np.ndarray    # float64 [n_events]; risk of the latest input CDM (LRP / delta-target anchor)
    feature_names: list[str]

    @property
    def max_len(self) -> int:
        return int(self.values.shape[1])

    def take(self, keys) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pos = self.index.get_indexer(pd.Index(keys))
        if (pos < 0).any():
            raise KeyError(f"{int((pos < 0).sum())} event keys have no input sequence")
        return self.values[pos], self.lengths[pos], self.latest_risk[pos]


def step_features(seq: pd.DataFrame) -> pd.DataFrame:
    """Per-CDM feature columns (rows aligned with ``seq``; ``seq`` sorted by event_key, step)."""
    cols: dict[str, np.ndarray] = {}
    for c in seq.columns:
        if c in NON_FEATURE_COLUMNS or not pd.api.types.is_numeric_dtype(seq[c]):
            continue
        v = seq[c].to_numpy(float)
        if _is_linear(c):
            cols[c] = v
        else:
            cols[f"slog_{c}"] = signed_log(v)
    prev = seq.groupby("event_key", sort=False)["time_to_tca"].shift(1)
    cols["gap_days"] = (prev - seq["time_to_tca"]).fillna(0.0).to_numpy(float)
    ctype = seq["c_object_type"].astype("string")
    for t in OBJECT_TYPES:
        cols[f"type_{t.lower().replace(' ', '_')}"] = (ctype == t).fillna(False).to_numpy(float)
    cols["miss_velocity_cov"] = seq["t_sigma_rdot"].isna().to_numpy(float)
    cols["miss_space_weather"] = seq["F10"].isna().to_numpy(float)
    cols["miss_rcs"] = seq["c_rcs_estimate"].isna().to_numpy(float)
    return pd.DataFrame(cols, index=seq.index)


def build_store(seq: pd.DataFrame, cutoff_days: float) -> SequenceStore:
    """Build the padded store from long-format input CDMs (``sequences.parquet``). Fails loudly on leakage."""
    if (seq["time_to_tca"] < cutoff_days).any():
        raise ValueError("sequences contain CDMs issued after the cutoff; they must hold input CDMs only")
    if seq.duplicated(["event_key", "step"]).any():
        raise ValueError("duplicate (event_key, step) rows in sequences")
    seq = seq.sort_values(["event_key", "step"], kind="stable").reset_index(drop=True)
    keys = seq["event_key"].to_numpy()
    same = keys[1:] == keys[:-1]
    if (np.diff(seq["time_to_tca"].to_numpy(float))[same] >= 0).any():
        raise ValueError("time_to_tca must strictly decrease within each event's sequence")

    feats = step_features(seq)
    mat = feats.to_numpy(np.float32)
    uniq, start, counts = np.unique(keys, return_index=True, return_counts=True)  # keys sorted -> contiguous blocks
    n, T, F = len(uniq), int(counts.max()), mat.shape[1]
    values = np.full((n, T, F), np.nan, dtype=np.float32)
    event_pos = np.repeat(np.arange(n), counts)
    step_pos = np.arange(len(keys)) - np.repeat(start, counts)
    values[event_pos, step_pos] = mat
    latest = seq["risk"].to_numpy(float)[start + counts - 1]
    return SequenceStore(pd.Index(uniq, name="event_key"), values, counts.astype(np.int64), latest,
                         list(feats.columns))
