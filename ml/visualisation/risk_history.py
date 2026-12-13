"""Risk-history chart of one conjunction event: what the model saw, what it predicted, what happened.

* **input CDMs** (``time_to_tca >= cutoff``, final excluded): the only information available at prediction time;
* **CDMs after the cutoff** (never model inputs) and the **final CDM** (the target), when they are known;
* the 2-day cutoff, the high-risk threshold, and the **predicted final log10 Pc with its interval**.

Values below the display floor (default −12, including the −30 "negligible" sentinel) are drawn as downward
triangles on the bottom edge rather than stretching the axis. The dashboard draws the same chart interactively
(``frontend/src/components/RiskHistoryChart.tsx``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml.data_processing.report import C_GRID, C_SURFACE, C_TEXT, C_TEXT2, _style

C_INPUT, C_PRED = "#2a78d6", "#eb6834"  # categorical slots 1-2 of the report palette


def _floored(y: np.ndarray, floor: float) -> tuple[np.ndarray, np.ndarray]:
    below = y < floor
    return np.where(below, floor, y), below


def plot_risk_history(ax, cdms: pd.DataFrame, cutoff: float = 2.0, threshold: float = -6.0,
                      prediction: dict | None = None, floor: float = -12.0, title: str | None = None,
                      legend: bool = True) -> None:
    """``cdms``: all known CDMs of one event (``time_to_tca``, ``risk``), in issue order. The last row is treated as
    the final CDM only when ``final_known`` is not False in ``cdms.attrs``. ``prediction``: ``point``, ``lower``,
    ``upper`` (log10 Pc) and optional ``label``."""
    t = cdms["time_to_tca"].to_numpy(float)
    y = cdms["risk"].to_numpy(float)
    final_known = cdms.attrs.get("final_known", True) and len(t) > 0 and t[-1] < cutoff
    is_final = np.zeros(len(t), bool)
    if final_known:
        is_final[-1] = True
    is_input = (t >= cutoff) & ~is_final
    after = ~is_input & ~is_final

    yd, below = _floored(y, floor)
    for mask, color, label, z in ((is_input, C_INPUT, "input CDMs (model input)", 3),
                                  (after, C_TEXT2, "after the cutoff (not used)", 2)):
        if mask.any():
            ax.plot(t[mask], yd[mask], color=color, linewidth=2, zorder=z, alpha=1 if z == 3 else 0.6)
            ax.plot(t[mask & ~below], yd[mask & ~below], "o", color=color, markersize=6, zorder=z + 1,
                    markeredgecolor=C_SURFACE, markeredgewidth=1.5, label=label)
            if (mask & below).any():
                ax.plot(t[mask & below], yd[mask & below], "v", color=color, markersize=7, zorder=z + 1,
                        markeredgecolor=C_SURFACE, markeredgewidth=1.5)
    if final_known:
        ax.plot(t[-1], yd[-1], "v" if below[-1] else "o", markersize=10, markerfacecolor=C_SURFACE,
                markeredgecolor=C_TEXT, markeredgewidth=2, zorder=6, label="final CDM (target)")
    if prediction is not None:
        x = t[-1] if final_known else min(0.5, cutoff / 2)
        lo, hi = max(prediction["lower"], floor), max(prediction["upper"], floor)
        ax.plot([x, x], [lo, hi], color=C_PRED, linewidth=6, alpha=0.45, solid_capstyle="round", zorder=4)
        ax.plot(x, max(prediction["point"], floor), "D", color=C_PRED, markersize=7, markeredgecolor=C_SURFACE,
                markeredgewidth=1.5, zorder=5, label=prediction.get("label", "prediction (90% interval)"))

    ax.axvline(cutoff, color=C_TEXT2, linewidth=1, linestyle="--", zorder=1)
    ax.axhline(threshold, color=C_TEXT2, linewidth=1, linestyle=":", zorder=1)
    ax.text(cutoff, 0.3, f" {cutoff:g}-day cutoff", color=C_TEXT2, fontsize=8, va="bottom", ha="left")
    ax.text(max(t.max(), cutoff) + 0.25, threshold + 0.2, f"high risk ≥ {threshold:g}", color=C_TEXT2, fontsize=8,
            va="bottom", ha="left")
    _style(ax)
    ax.grid(axis="y", color=C_GRID, linewidth=0.8)
    ax.set_ylim(floor - 0.8, 0.8)
    ax.set_xlim(max(t.max(), cutoff) + 0.3, min(t.min(), 0.0) - 0.2)  # time runs towards TCA (left to right)
    ax.set_xlabel("time to closest approach [days]")
    ax.set_ylabel("log10 Pc")
    if title:
        ax.set_title(title, loc="left", fontsize=10)
    if legend:
        ax.legend(frameon=False, labelcolor=C_TEXT2, fontsize=7, loc="lower left")
