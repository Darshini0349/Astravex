"""Approximate dating of anonymised ESA conjunction events from daily space-weather indices.

Why
---
The ESA files contain no absolute timestamps, so a chronological split cannot be built directly. Each CDM does
carry the daily space-weather indices used for its orbit propagation. Phase 2 investigations showed:

* ESA ``SSN`` / ``AP`` equal CelesTrak's ``ISN`` / ``AP_AVG`` of the CDM creation day (exact integers);
* ESA ``F10`` matches ``F10.7_OBS`` within ~1 unit; ESA ``F3M`` matches the *trailing* 81-day mean.

Method
------
For an event with CDMs at ``time_to_tca`` = tt_j, an unknown TCA ``T`` implies creation day ``floor(T - tt_j)``
for every CDM. A candidate ``T`` scores the share of CDMs whose (SSN, AP, F10±tol) agree with the history on
their implied creation day. Candidates are generated from every CDM's matching days, covering the exact interval
``[day + tt_j, day + 1 + tt_j)`` on an hourly grid. The best-scoring candidates give the TCA estimate; it is
*accepted* only if the score and the spread of equally good candidates pass the configured thresholds.

Validation (reported in research/model_ready_report.md) uses signals NOT used in matching: ESA ``F3M`` vs the
CelesTrak trailing 81-day mean, and the date of the CDM format change (velocity covariance appears in 2016).

Scope: dates are used ONLY to assign chronological splits -- never as model inputs, never to identify objects.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ml.config import DataConfig, DatingConfig, load_config
from ml.utils.logging import get_logger

log = get_logger(__name__)
_HOURLY = np.arange(24) / 24.0


def download_space_weather(cfg: DataConfig | None = None, force: bool = False) -> Path:
    """Fetch CelesTrak SW-All.csv (no published checksum: we record sha256 + retrieval time for provenance)."""
    cfg = cfg or load_config()
    dest = cfg.space_weather_file
    source_json = dest.parent / "SOURCE.json"
    if dest.exists() and not force:
        if not source_json.exists():  # file obtained earlier without provenance: record what we can
            content = dest.read_bytes()
            mtime = datetime.fromtimestamp(dest.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
            _write_source(source_json, cfg.space_weather.url, mtime, content)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(cfg.space_weather.url, timeout=60)
    resp.raise_for_status()
    tmp = dest.with_name(dest.name + ".part")
    tmp.write_bytes(resp.content)
    tmp.replace(dest)
    _write_source(source_json, cfg.space_weather.url, datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  resp.content)
    log.info("downloaded %s (%d bytes)", dest, len(resp.content))
    return dest


def _write_source(path: Path, url: str, retrieved_at: str, content: bytes) -> None:
    meta = {"source": url, "retrieved_at_utc": retrieved_at, "sha256": hashlib.sha256(content).hexdigest(),
            "bytes": len(content), "use": "approximate event dating for chronological splits only (never a feature)"}
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


@dataclass
class SpaceWeatherHistory:
    """Daily indices on a contiguous day grid starting at ``day0`` (index i = day0 + i days)."""

    day0: pd.Timestamp
    ssn: np.ndarray
    ap: np.ndarray
    f10: np.ndarray
    f10_last81: np.ndarray

    @classmethod
    def from_csv(cls, path: Path, start: str, end: str) -> "SpaceWeatherHistory":
        sw = pd.read_csv(path, parse_dates=["DATE"])
        sw = sw[(sw["DATE"] >= start) & (sw["DATE"] <= end)].sort_values("DATE").reset_index(drop=True)
        expected = pd.date_range(sw["DATE"].iloc[0], sw["DATE"].iloc[-1], freq="D")
        if len(expected) != len(sw) or not (sw["DATE"].to_numpy() == expected.to_numpy()).all():
            raise ValueError("space-weather history has missing or duplicated days in the dating window")
        return cls(day0=sw["DATE"].iloc[0], ssn=sw["ISN"].to_numpy(float), ap=sw["AP_AVG"].to_numpy(float),
                   f10=sw["F10.7_OBS"].to_numpy(float), f10_last81=sw["F10.7_OBS_LAST81"].to_numpy(float))

    def __len__(self) -> int:
        return len(self.ssn)

    def key_index(self) -> dict[tuple[float, float], np.ndarray]:
        idx: dict[tuple[float, float], list[int]] = {}
        for i, k in enumerate(zip(self.ssn, self.ap)):
            idx.setdefault(k, []).append(i)
        return {k: np.asarray(v) for k, v in idx.items()}


def _date_one_event(tt, s, a, f, hist: SpaceWeatherHistory, index, params: DatingConfig):
    """Return (tca_day, span_days, score) for one event; tca_day is fractional days since hist.day0."""
    starts = [index.get((s[j], a[j]), np.empty(0)) + tt[j] for j in range(len(tt))]
    starts = np.concatenate(starts)
    if starts.size == 0:
        return np.nan, np.nan, 0.0
    cand = np.unique((np.unique(starts)[:, None] + _HOURLY[None, :]).ravel())
    day = np.floor(cand[:, None] - tt[None, :]).astype(np.int64)  # implied creation day of every CDM
    inside = (day >= 0) & (day < len(hist))
    d = np.clip(day, 0, len(hist) - 1)
    match = inside & (hist.ssn[d] == s) & (hist.ap[d] == a) & (np.abs(hist.f10[d] - f) <= params.f10_tolerance)
    score = match.mean(axis=1)
    best = score.max()
    tbest = cand[score == best]
    span = int(np.floor(tbest).max() - np.floor(tbest).min())
    return float(np.median(tbest)), span, float(best)


def date_events(cdms: pd.DataFrame, hist: SpaceWeatherHistory, params: DatingConfig) -> pd.DataFrame:
    """Estimate the TCA date of every event. ``cdms`` may contain all CDMs (incl. < 2 d): dates are metadata."""
    index = hist.key_index()
    rows = []
    usable = cdms.dropna(subset=["SSN", "AP", "F10"])
    for eid, g in usable.groupby("event_id", sort=False):
        tca_day, span, score = _date_one_event(g["time_to_tca"].to_numpy(), g["SSN"].to_numpy(), g["AP"].to_numpy(),
                                               g["F10"].to_numpy(), hist, index, params)
        rows.append((eid, tca_day, span, score, len(g)))
    out = pd.DataFrame(rows, columns=["event_id", "tca_day", "tca_span_days", "dating_score", "n_sw_cdms"])
    out = out.set_index("event_id").reindex(pd.unique(cdms["event_id"]))  # events without usable indices -> NaN
    out.index.name = "event_id"
    out["n_sw_cdms"] = out["n_sw_cdms"].fillna(0).astype("int64")
    out["dating_score"] = out["dating_score"].fillna(0.0)
    out["tca_est"] = hist.day0 + pd.to_timedelta(out["tca_day"], unit="D")
    out["date_accepted"] = (out["dating_score"] >= params.min_score) & (out["tca_span_days"] <= params.max_tca_span_days)
    return out.drop(columns="tca_day")


def validation_signals(cdms: pd.DataFrame, dated: pd.DataFrame, hist: SpaceWeatherHistory) -> pd.DataFrame:
    """Per accepted event: |ESA F3M - CelesTrak trailing-81 mean| (median over CDMs) and the CDM format flag.

    Neither signal is used in matching, so they are independent checks of the inferred dates.
    """
    acc = dated[dated["date_accepted"]]
    sub = cdms[cdms["event_id"].isin(acc.index)].join(acc["tca_est"], on="event_id")
    tca_day = (sub["tca_est"] - hist.day0) / pd.Timedelta(days=1)
    day = np.clip(np.floor(tca_day - sub["time_to_tca"]).astype("int64"), 0, len(hist) - 1).to_numpy()
    # NB: compute the missing flag BEFORE grouping -- groupby().first() would skip NaN and hide missingness.
    sub = sub.assign(f3m_abs_diff=np.abs(sub["F3M"].to_numpy() - hist.f10_last81[day]),
                     vel_missing=sub["t_sigma_rdot"].isna())
    g = sub.groupby("event_id")
    return pd.DataFrame({
        "tca_est": acc["tca_est"],
        "f3m_abs_diff": g["f3m_abs_diff"].median(),
        "velocity_cov_missing_first_cdm": g["vel_missing"].first(),
    })
