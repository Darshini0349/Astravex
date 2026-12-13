"""Three-way decision policy (methodology.md section 6). Research decision support, NOT a manoeuvre command.

With a prediction interval ``[L, U]`` for the final log10 Pc and a threshold ``tau``:

* **MANOEUVRE**        -- ``L >= tau``: even the optimistic end of the interval is at or above the threshold;
* **NO-MANOEUVRE**     -- ``U < tau``: even the pessimistic end is below it;
* **REVIEW REQUIRED**  -- the interval straddles ``tau``, or (configurable) the input is out of distribution, or the
  calibrated high-risk classifier raises an alarm on an event the interval would dismiss.

The escalations only ever move an event *towards* human review, never away from it (recall-first, like the F2
metric and the NASA CARA recommendation to use ML for triage).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MANOEUVRE, NO_MANOEUVRE, REVIEW = "MANOEUVRE", "NO-MANOEUVRE", "REVIEW REQUIRED"
RECOMMENDATIONS = (MANOEUVRE, REVIEW, NO_MANOEUVRE)


@dataclass
class PolicyConfig:
    manoeuvre_threshold_log10: float = -6.0
    escalate_on_ood: bool = True
    escalate_on_classifier_alarm: bool = True

    @classmethod
    def from_dict(cls, d: dict) -> "PolicyConfig":
        return cls(**{k: d[k] for k in ("manoeuvre_threshold_log10", "escalate_on_ood", "escalate_on_classifier_alarm")
                      if k in d})


def recommend(lower, upper, ood=None, classifier_alarm=None,
              cfg: PolicyConfig | None = None) -> tuple[np.ndarray, list[str]]:
    """Recommendation and a one-line reason per event."""
    cfg = cfg or PolicyConfig()
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    if np.any(lower > upper):
        raise ValueError("lower bound above upper bound")
    tau = cfg.manoeuvre_threshold_log10
    rec = np.where(lower >= tau, MANOEUVRE, np.where(upper < tau, NO_MANOEUVRE, REVIEW)).astype(object)
    why = np.where(rec == MANOEUVRE, f"prediction interval entirely at or above {tau:g}",
                   np.where(rec == NO_MANOEUVRE, f"prediction interval entirely below {tau:g}",
                            f"prediction interval straddles {tau:g}")).astype(object)
    if cfg.escalate_on_classifier_alarm and classifier_alarm is not None:
        m = (rec == NO_MANOEUVRE) & np.asarray(classifier_alarm, bool)
        rec[m], why[m] = REVIEW, "calibrated classifier flags high risk although the interval is below the threshold"
    if cfg.escalate_on_ood and ood is not None:
        m = np.asarray(ood, bool) & (rec != REVIEW)
        rec[m], why[m] = REVIEW, "input outside the training distribution"
    return rec.astype(str), list(why)


def policy_summary(rec: np.ndarray, y_high: np.ndarray) -> dict:
    """Operational metrics of a set of recommendations against the true high-risk label."""
    rec, y_high = np.asarray(rec), np.asarray(y_high, bool)
    n, n_pos = len(rec), int(y_high.sum())
    out = {"n": n, "n_high_risk": n_pos}
    for r, key in ((MANOEUVRE, "manoeuvre"), (REVIEW, "review"), (NO_MANOEUVRE, "no_manoeuvre")):
        m = rec == r
        out[f"n_{key}"] = int(m.sum())
        out[f"high_risk_in_{key}"] = int((m & y_high).sum())
    out["review_rate"] = out["n_review"] / n if n else float("nan")
    # dangerous misses: truly high-risk events the policy dismissed without review
    out["missed_high_risk"] = out["high_risk_in_no_manoeuvre"]
    out["missed_high_risk_rate"] = out["missed_high_risk"] / n_pos if n_pos else float("nan")
    out["manoeuvre_precision"] = (out["high_risk_in_manoeuvre"] / out["n_manoeuvre"]) if out["n_manoeuvre"] else float("nan")
    out["false_manoeuvres"] = out["n_manoeuvre"] - out["high_risk_in_manoeuvre"]
    return out
