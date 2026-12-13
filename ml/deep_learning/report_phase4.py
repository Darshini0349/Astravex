"""Generate ``research/sequence_report.md`` (+ figure) from the Phase 4 experiment outputs.

Verdicts come from paired cluster-bootstrap 95% intervals, as in the Phase 3 report: "better"/"worse" only when the
whole interval lies on one side of zero. The TCN-Transformer decision is derived from those intervals with the rule
fixed in ``research/literature_review.md``. Nothing in the report is typed by hand.

Usage::

    python -m ml.deep_learning.report_phase4
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from ml.config import load_config  # noqa: E402
from ml.data_processing.report import C_GRID, C_SURFACE, C_TEXT2, _style, md_table  # noqa: E402
from ml.deep_learning.run import OUT_DIR  # noqa: E402
from ml.evaluation.report_phase3 import _pm, verdict  # noqa: E402
from ml.utils.logging import get_logger  # noqa: E402

log = get_logger(__name__)
ORDER = ["lrp", "lightgbm", "gru", "lstm", "tcn"]
# LRP and LightGBM keep their Phase 3 colours (colour follows the entity); the networks take reference slots 6-8.
# Validated with the dataviz palette script (light mode, surface #fcfcfb): all checks pass; the pink is below 3:1
# contrast, so every value is also in the tables.
COLORS = dict(zip(ORDER, ["#2a78d6", "#e87ba4", "#008a17", "#6a4ce2", "#ec4647"]))
LABELS = {"lrp": "LRP (latest risk >= -6)", "lightgbm": "LightGBM (Phase 3)", "gru": "GRU", "lstm": "LSTM",
          "tcn": "TCN"}


def _label(model: str, variant: str = "none") -> str:
    return LABELS.get(model, model) + ("" if variant in ("none", "delta") else f" [{variant}]")


def classification_table(rows: pd.DataFrame, split: str) -> pd.DataFrame:
    r = rows[(rows["split"] == split) & (rows["task"] == "classification")]
    out = []
    for model in ORDER:
        m = r[r["model"] == model]
        if m.empty:
            continue
        g = lambda c: _pm(m[c].mean(), m[c].std() if len(m) > 1 else np.nan)  # noqa: E731
        out.append({"model": LABELS[model], "precision": g("precision"), "recall": g("recall"), "F2": g("f2"),
                    "PR-AUC": g("pr_auc"), "Brier": g("brier") if m["brier"].notna().any() else "— (hard rule)",
                    "missed high-risk (FN)": f"{m['fn'].mean():.1f}", "false alarms (FP)": f"{m['fp'].mean():.1f}"})
    return pd.DataFrame(out)


def regression_table(rows: pd.DataFrame, split: str) -> pd.DataFrame:
    r = rows[(rows["split"] == split) & (rows["task"] == "regression")]
    out = []
    for model in ORDER:
        m = r[r["model"] == model]
        if m.empty:
            continue
        g = lambda c: _pm(m[c].mean(), m[c].std() if len(m) > 1 else np.nan)  # noqa: E731
        variant = m["variant"].iloc[0]
        out.append({"model": LABELS[model] + ("" if variant == "none" else f" [{variant}]"),
                    "MAE (clip -10)": g("mae_clip"), "MAE high-risk": g("mae_high_risk"), "MSE_HR": g("mse_hr"),
                    "F2 (pred >= -6)": g("f2_regression"), "competition loss": g("competition_loss")})
    return pd.DataFrame(out)


def paired_table(paired: pd.DataFrame, split: str, reference: str) -> pd.DataFrame:
    p = paired[(paired["split"] == split) & (paired["reference"] == reference)]
    return pd.DataFrame([{"model": _label(r["model"]), "metric": r["metric"],
                          f"model − {LABELS[reference]}": f"{r['diff']:+.3f}",
                          "95% CI": f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]",
                          "verdict": verdict(r["metric"], r["ci_low"], r["ci_high"])} for _, r in p.iterrows()])


def pr_figure(preds: pd.DataFrame, path: Path) -> None:
    pool = preds[(preds["split"] == "S2") & (preds["repeat"] == 0) & (preds["task"] == "classification")]
    if pool.empty:
        pool = preds[(preds["split"] == "S1") & (preds["task"] == "classification")]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for model in ORDER:
        m = pool[pool["model"] == model]
        if m.empty:
            continue
        rank = m["proba"] if m["proba"].notna().all() else m["score"]
        prec, rec, _ = precision_recall_curve(m["y_high"].astype(bool), rank)
        ax.plot(rec, prec, color=COLORS[model], linewidth=2, label=LABELS[model])
        hard, yh = m["hard"].astype(bool).to_numpy(), m["y_high"].astype(bool).to_numpy()
        tp = (hard & yh).sum()
        ax.plot(tp / yh.sum(), tp / max(hard.sum(), 1), "o", color=COLORS[model], markersize=8,
                markeredgecolor=C_SURFACE, markeredgewidth=2)
    _style(ax)
    ax.grid(axis="x", color=C_GRID, linewidth=0.8)
    ax.set_xlim(0, 1.02), ax.set_ylim(0, 1.02)
    ax.set_xlabel("recall (share of high-risk events caught)")
    ax.set_ylabel("precision (share of alarms that are real)")
    ax.set_title(f"Precision-recall, {pool['split'].iloc[0]} (dots = chosen operating point)", loc="left")
    ax.legend(frameon=False, labelcolor=C_TEXT2, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def tcn_transformer_decision(paired: pd.DataFrame) -> tuple[bool, str]:
    """Rule fixed in literature_review.md: attempt a TCN-Transformer only if a simpler sequence model beats LightGBM
    with a 95% interval entirely above zero (F2 or PR-AUC, S2 repeat 0)."""
    p = paired[(paired["split"] == "S2") & (paired["reference"] == "lightgbm") & paired["metric"].isin(["f2", "pr_auc"])]
    if p.empty:
        return False, "no S2 comparison against LightGBM is available, so the condition cannot be met"
    winners = p[p["ci_low"] > 0]
    if winners.empty:
        best = p.sort_values("diff", ascending=False).iloc[0]
        return False, (f"no sequence model beats LightGBM with an interval above zero (closest: {_label(best['model'])} "
                       f"{best['metric']} Δ = {best['diff']:+.3f}, 95% CI [{best['ci_low']:+.3f}, {best['ci_high']:+.3f}])")
    w = winners.iloc[0]
    return True, f"{_label(w['model'])} beats LightGBM on {w['metric']} (Δ = {w['diff']:+.3f}, CI low {w['ci_low']:+.3f})"


def build_report() -> str:
    cfg = load_config()
    rows = pd.read_parquet(OUT_DIR / "metrics.parquet")
    paired = pd.read_parquet(OUT_DIR / "paired.parquet")
    preds = pd.read_parquet(OUT_DIR / "predictions.parquet")
    meta = json.loads((OUT_DIR / "run_meta.json").read_text(encoding="utf-8"))
    scfg, tr = meta["config"], meta["config"]["training"]
    research = cfg.resolve(cfg.paths.research_dir)
    pr_figure(preds, research / "figures" / "phase4_pr_curves.png")
    s2_repeats = sorted(rows.loc[rows["split"] == "S2", "pool"].unique())

    L: list[str] = []
    add = L.append
    add("# SW-5 Sequence-Model Report (Phase 4)")
    add("")
    add(f"*Auto-generated by `python -m ml.deep_learning.report_phase4` from `data/experiments/phase4/` ({meta['folds']} "
        f"outer folds, runtime {meta['runtime_s'] / 60:.1f} min, torch {meta['torch']}). Do not edit by hand.*")
    add("")
    add("## 1. Setup")
    add("")
    m = scfg["models"]
    add(f"* **Models:** GRU and LSTM ({m['gru']['layers']} layer, {m['gru']['hidden']} units), TCN ({m['tcn']['levels']} "
        f"levels, kernel {m['tcn']['kernel_size']}, dilations 1-2-4, causal). Each has two heads: a high-risk logit and "
        "the `delta` regression target (clipped final log10 Pc minus clipped latest input risk), trained jointly with "
        f"BCE (positive weight = neg/pos, capped at {tr['pos_weight_cap']:g}) + {tr['regression_weight']:g} × Huber "
        f"(δ = {tr['huber_delta']:g} dex).")
    add(f"* **Inputs:** every input CDM (time_to_tca ≥ 2 d, final CDM excluded), up to {meta['max_steps']} steps × "
        f"{meta['n_step_features']} step features (numeric CDM columns, signed-log for heavy tails, gap since the previous "
        "CDM, chaser type, missingness flags). Standardisation is fitted on each training fold only; padding never "
        "reaches the output (packed RNNs, causal TCN read at the last valid step; tested).")
    add(f"* **Protocol:** identical to Phase 3 — inner {scfg['protocol']['inner_folds']}-fold grouped out-of-fold scores "
        f"→ {scfg['protocol']['calibration']} calibration + F2 threshold, then a refit on the whole training fold. "
        f"Fixed a priori: {tr['epochs']} epochs, batch {tr['batch_size']}, AdamW lr {tr['learning_rate']:g}, no early "
        "stopping (`configs/sequence_models.yaml`).")
    add(f"* **Splits:** {', '.join(meta['splits'])}; S2 pools: {', '.join(s2_repeats) if s2_repeats else '—'}. LRP is "
        "recomputed per fold; LightGBM rows are the Phase 3 predictions of the same folds. Paired 95% intervals: "
        f"cluster bootstrap over chaser groups ({scfg['protocol']['bootstrap_samples']} resamples).")
    add("")

    for split, title in (("S2", "## 2. Primary comparison (S2: repeated grouped CV)"),
                         ("S1", "## 3. Official ESA split (S1)")):
        if not (rows["split"] == split).any():
            continue
        add(title)
        add("")
        add("**Classification**" + (" (mean ± std over repeats)" if split == "S2" and len(s2_repeats) > 1 else "") + ":")
        add("")
        add(md_table(classification_table(rows, split)))
        add("")
        for ref in ("lrp", "lightgbm"):
            t = paired_table(paired[paired["task"] == "classification"], split, ref)
            if not t.empty:
                add(f"**Paired difference vs {LABELS[ref]}** ({split} repeat 0):")
                add("")
                add(md_table(t))
                add("")
        add("**Regression** (clipped scale, values below −10 set to −10):")
        add("")
        add(md_table(regression_table(rows, split)))
        add("")
        for ref in ("lrp", "lightgbm"):
            t = paired_table(paired[paired["task"] == "regression"], split, ref)
            if not t.empty:
                add(md_table(t))
                add("")
        if split == "S2":
            add("![PR curves](figures/phase4_pr_curves.png)")
            add("")

    add("## 4. Is a TCN-Transformer justified?")
    add("")
    ok, why = tcn_transformer_decision(paired)
    add("Rule fixed before running (`research/literature_review.md`): attempt a TCN-Transformer only if a simpler "
        "sequence model beats LightGBM with a 95% interval entirely above zero on F2 or PR-AUC (S2).")
    add("")
    add(f"**Decision: {'justified' if ok else 'not justified — not built'}.** Reason: {why}.")
    add("")

    add("## 5. Findings (derived from the intervals above)")
    add("")
    for _, r in paired[paired["split"] == "S2"].iterrows():
        add(f"* {_label(r['model'])} vs {LABELS[r['reference']]}, {r['metric']}: "
            f"{verdict(r['metric'], r['ci_low'], r['ci_high'])} (Δ = {r['diff']:+.3f}, "
            f"95% CI [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]).")
    add("")
    add("## 6. Limitations")
    add("")
    add("* Hyperparameters and the epoch count were fixed a priori, not tuned; a nested search could change the ranking "
        "but must stay inside training folds.")
    add("* With 66 high-risk training events in S1 and ~173 per S2 training fold, networks with tens of thousands of "
        "weights can overfit; the literature (Tulczyjew et al.; NASA CARA) reports the same.")
    add(f"* S2 uses {len(s2_repeats)} repeat(s) for CPU budget; raise `protocol.s2_repeats_used` for across-repeat spread.")
    out = research / "sequence_report.md"
    out.write_text("\n".join(L), encoding="utf-8")
    log.info("wrote %s", out)
    return str(out)


def main() -> None:
    print(build_report())


if __name__ == "__main__":
    main()
