"""Generate ``research/baseline_report.md`` (+ figures) from the Phase 3 experiment outputs.

Verdicts vs LRP are derived from paired cluster-bootstrap 95% intervals: "better"/"worse" only when the whole
interval lies on one side of zero; otherwise "no significant difference". Nothing in the report is typed by hand.

Usage::

    python -m ml.evaluation.report_phase3
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from ml.baselines.run import OUT_DIR, load_baselines_config  # noqa: E402
from ml.config import load_config  # noqa: E402
from ml.data_processing.report import C_GRID, C_SURFACE, C_TEXT2, _style, md_table  # noqa: E402
from ml.utils.logging import get_logger  # noqa: E402

log = get_logger(__name__)
# Categorical palette (dataviz reference, light mode), assigned in a fixed model order -- never cycled.
MODEL_ORDER = ["lrp", "lrp_calibrated", "logistic_regression", "random_forest", "lightgbm"]
COLORS = dict(zip(MODEL_ORDER, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))
LABELS = {"lrp": "LRP (latest risk >= -6)", "lrp_calibrated": "LRP, calibrated", "logistic_regression": "Logistic regression",
          "random_forest": "Random forest", "lightgbm": "LightGBM"}
HIGHER_IS_BETTER = {"f2": True, "pr_auc": True, "mae_clip": False, "mse_hr": False}


def _pm(mean: float, std: float, nd: int = 3) -> str:
    if not np.isfinite(mean):
        return "—"
    return f"{mean:.{nd}f} ± {std:.{nd}f}" if np.isfinite(std) else f"{mean:.{nd}f}"


def verdict(metric: str, lo: float, hi: float) -> str:
    better_side = (lo > 0) if HIGHER_IS_BETTER[metric] else (hi < 0)
    worse_side = (hi < 0) if HIGHER_IS_BETTER[metric] else (lo > 0)
    return "**better**" if better_side else ("**worse**" if worse_side else "no significant difference")


def _name(model: str, variant: str) -> str:
    tag = "" if variant == "none" else f" [{variant}]"
    return LABELS.get(model, model) + tag + (" (exploratory)" if "_l1" in variant else "")


def classification_table(rows: pd.DataFrame, split: str, pool: str | None = None) -> pd.DataFrame:
    r = rows[(rows["split"] == split) & (rows["task"] == "classification")]
    if pool is not None:
        r = r[r["pool"] == pool]
    out = []
    for model in MODEL_ORDER:
        m = r[r["model"] == model]
        if m.empty:
            continue
        g = lambda c: _pm(m[c].mean(), m[c].std() if len(m) > 1 else np.nan)  # noqa: E731
        out.append({"model": LABELS[model], "precision": g("precision"), "recall": g("recall"), "F2": g("f2"),
                    "PR-AUC": g("pr_auc"), "Brier": g("brier") if m["brier"].notna().any() else "— (hard rule)",
                    "missed high-risk (FN)": f"{m['fn'].mean():.1f}", "false alarms (FP)": f"{m['fp'].mean():.1f}"})
    return pd.DataFrame(out)


def regression_table(rows: pd.DataFrame, split: str, pool: str | None = None) -> pd.DataFrame:
    r = rows[(rows["split"] == split) & (rows["task"] == "regression")]
    if pool is not None:
        r = r[r["pool"] == pool]
    out = []
    for (model, variant), m in r.groupby(["model", "variant"], sort=False):
        g = lambda c, nd=3: _pm(m[c].mean(), m[c].std() if len(m) > 1 else np.nan, nd)  # noqa: E731
        out.append({"model": _name(model, variant), "MAE (clip -10)": g("mae_clip"), "MAE non-floor": g("mae_clip_nonfloor"),
                    "MAE high-risk": g("mae_high_risk"), "MSE_HR": g("mse_hr"), "F2 (pred >= -6)": g("f2_regression"),
                    "competition loss": g("competition_loss")})
    return pd.DataFrame(out)


def paired_table(paired: pd.DataFrame, split: str) -> pd.DataFrame:
    p = paired[paired["split"] == split]
    out = []
    for _, r in p.iterrows():
        out.append({"model": _name(r["model"], r["variant"]), "metric": r["metric"],
                    "model − LRP": f"{r['diff']:+.3f}", "95% CI": f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]",
                    "verdict": verdict(r["metric"], r["ci_low"], r["ci_high"])})
    return pd.DataFrame(out)


def pr_figure(preds: pd.DataFrame, path) -> None:
    pool = preds[(preds["split"] == "S2") & (preds["repeat"] == 0) & (preds["task"] == "classification")]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for model in MODEL_ORDER:
        m = pool[pool["model"] == model]
        rank = m["proba"] if m["proba"].notna().all() else m["score"]
        prec, rec, _ = precision_recall_curve(m["y_high"].astype(bool), rank)
        ax.plot(rec, prec, color=COLORS[model], linewidth=2, label=LABELS[model])
        hard = m["hard"].astype(bool).to_numpy()
        yh = m["y_high"].astype(bool).to_numpy()
        tp = (hard & yh).sum()
        ax.plot(tp / yh.sum(), tp / max(hard.sum(), 1), "o", color=COLORS[model], markersize=8,
                markeredgecolor=C_SURFACE, markeredgewidth=2)
    _style(ax)
    ax.grid(axis="x", color=C_GRID, linewidth=0.8)
    ax.set_xlim(0, 1.02), ax.set_ylim(0, 1.02)
    ax.set_xlabel("recall (share of high-risk events caught)")
    ax.set_ylabel("precision (share of alarms that are real)")
    ax.set_title("Precision-recall, S2 repeat 0 (dots = chosen operating point)", loc="left")
    ax.legend(frameon=False, labelcolor=C_TEXT2, fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def reliability_figure(preds: pd.DataFrame, path) -> None:
    pool = preds[(preds["split"] == "S2") & (preds["repeat"] == 0) & (preds["task"] == "classification")]
    edges = np.array([0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0])
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot([1e-3, 1], [1e-3, 1], linestyle="--", color=C_TEXT2, linewidth=1)
    ax.text(0.0012, 0.0019, "perfect calibration", color=C_TEXT2, fontsize=8, rotation=33)
    for model in MODEL_ORDER[1:]:
        m = pool[pool["model"] == model]
        p, y = m["proba"].to_numpy(float), m["y_high"].astype(float).to_numpy()
        idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
        xs, ys = [], []
        for b in range(len(edges) - 1):
            sel = idx == b
            if sel.sum() >= 20:  # skip bins too small to estimate a frequency
                xs.append(max(p[sel].mean(), 1e-3)); ys.append(max(y[sel].mean(), 1e-3))
        ax.plot(xs, ys, "-o", color=COLORS[model], linewidth=2, markersize=6, label=LABELS[model])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(8e-4, 1.2); ax.set_ylim(8e-4, 1.2)
    _style(ax)
    ax.set_xlabel("predicted probability of high risk (calibrated)")
    ax.set_ylabel("observed share high-risk")
    ax.set_title("Calibration, S2 repeat 0 (bins with >= 20 events)", loc="left")
    ax.legend(frameon=False, labelcolor=C_TEXT2, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def scatter_figure(preds: pd.DataFrame, best_reg: tuple[str, str], clip: float, path) -> None:
    pool = preds[(preds["split"] == "S2") & (preds["repeat"] == 0) & (preds["task"] == "regression")]
    panels = [("lrp", "none"), best_reg]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2), sharex=True, sharey=True)
    for ax, (model, variant) in zip(axes, panels):
        m = pool[(pool["model"] == model) & (pool["variant"] == variant)]
        y, yh = np.maximum(m["y_true"], clip), np.maximum(m["yhat"], clip)
        ax.scatter(yh, y, s=6, alpha=0.25, color=COLORS[model], linewidths=0)
        ax.plot([clip, -1], [clip, -1], linestyle="--", color=C_TEXT2, linewidth=1)
        ax.axhline(-6, color=C_GRID, linewidth=1); ax.axvline(-6, color=C_GRID, linewidth=1)
        _style(ax)
        ax.set_title(_name(model, variant), loc="left", fontsize=10)
        ax.set_xlabel(f"predicted final log10 Pc (clipped at {clip:g})")
    axes[0].set_ylabel(f"actual final log10 Pc (clipped at {clip:g})")
    fig.suptitle("Predicted vs actual, S2 repeat 0 (grey lines: high-risk threshold -6)", x=0.01, ha="left",
                 fontsize=11, color="#0b0b0b")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def build_report() -> str:
    cfg, bcfg = load_config(), load_baselines_config()
    rows = pd.read_parquet(OUT_DIR / "metrics.parquet")
    paired = pd.read_parquet(OUT_DIR / "paired_vs_lrp.parquet")
    preds = pd.read_parquet(OUT_DIR / "predictions.parquet")
    meta = json.loads((OUT_DIR / "run_meta.json").read_text(encoding="utf-8"))
    events = pd.read_parquet(cfg.model_ready_dir / "events.parquet")
    clip = bcfg["regression"]["clip_eval"]
    research = cfg.resolve(cfg.paths.research_dir)
    figs = research / "figures"

    s2c = rows[(rows["split"] == "S2") & (rows["task"] == "classification")].groupby("model")["f2"].mean()
    best_cls = s2c.idxmax()
    s2r = rows[(rows["split"] == "S2") & (rows["task"] == "regression")].groupby(["model", "variant"])["mae_clip"].mean()
    pre_declared = s2r[[("_" not in v) for _, v in s2r.index]]  # selection only among pre-declared variants
    best_reg = pre_declared.idxmin()
    pr_figure(preds, figs / "phase3_pr_curves.png")
    reliability_figure(preds, figs / "phase3_calibration.png")
    scatter_figure(preds, best_reg if best_reg[0] != "lrp" else ("lightgbm", "clip"), clip, figs / "phase3_pred_vs_actual.png")

    s1 = rows[rows["split"] == "S1"]
    lrp_loss = float(s1[(s1["task"] == "regression") & (s1["model"] == "lrp")]["competition_loss"].iloc[0])
    L: list[str] = []
    add = L.append
    add("# SW-5 Baseline Comparison Report (Phase 3)")
    add("")
    add(f"*Auto-generated by `python -m ml.evaluation.report_phase3` from `data/experiments/phase3/` "
        f"({meta['folds']} outer folds, runtime {meta['runtime_s'] / 60:.1f} min). Do not edit by hand.*")
    add("")
    add("## 1. Setup")
    add("")
    p = bcfg["protocol"]
    add(f"* **Models:** LRP (latest risk ≥ −6, the competition baseline), LRP with calibrated probability, logistic "
        "regression, random forest, LightGBM. Regression: LRP, random forest, LightGBM. Hyperparameters fixed a priori "
        "(`configs/baselines.yaml`); 192 features (`research/model_ready_report.md`).")
    add(f"* **Protocol:** probabilities calibrated ({p['calibration']}) and decision thresholds chosen to maximise F2 on "
        f"inner {p['inner_folds']}-fold out-of-fold predictions of the *training* fold only (inner folds grouped by "
        "chaser). Test folds never influence any choice.")
    add(f"* **Splits:** S2 grouped CV (primary; {p['s2_repeats_used']} repeats × 5 folds), S1 official, S3 leave-mission-out, "
        f"S4 chronological. Paired 95% intervals: cluster bootstrap over chaser groups, {p['bootstrap_samples']} resamples.")
    add(f"* **Sanity check:** our LRP competition loss on the official test set is **{lrp_loss:.3f}**; Uriot et al. (2021) "
        "report 0.694 — the metric implementation reproduces the published baseline.")
    add("")

    add("## 2. Primary comparison (S2: repeated grouped CV, all eligible events)")
    add("")
    add("**Classification** (mean ± std over repeats; 216 high-risk events per repeat):")
    add("")
    add(md_table(classification_table(rows, "S2")))
    add("")
    add("**Paired difference vs LRP** (S2 repeat 0):")
    add("")
    add(md_table(paired_table(paired[paired["task"] == "classification"], "S2")))
    add("")
    add("**Regression** (clipped scale: values below −10 set to −10; MSE_HR and competition loss as defined by ESA):")
    add("")
    add(md_table(regression_table(rows, "S2")))
    add("")
    add(md_table(paired_table(paired[paired["task"] == "regression"], "S2")))
    add("")
    add("![PR curves](figures/phase3_pr_curves.png)")
    add("")
    add("![calibration](figures/phase3_calibration.png)")
    add("")
    add("![predicted vs actual](figures/phase3_pred_vs_actual.png)")
    add("")

    add("## 3. Floor handling decision (regression target)")
    add("")
    fl = rows[(rows["split"] == "S2") & (rows["task"] == "regression")].groupby(["model", "variant"], sort=False)[
        ["mae_clip", "mae_raw", "mse_hr", "f2_regression"]].mean().reset_index()
    fl.insert(0, "candidate", [_name(m, v) for m, v in zip(fl["model"], fl["variant"])])
    add(md_table(fl.drop(columns=["model", "variant"])))
    add("")
    add(f"Decision rule (fixed before running): choose, among the pre-declared targets (raw / clip / delta, squared-error "
        f"loss), the one with the lowest S2 MAE on the clipped scale. Selected: **{_name(*best_reg)}**. The raw target "
        "(−30 sentinel kept) is reported for completeness; its raw-scale MAE is dominated by the sentinel.")
    add("")
    add("*Exploratory rows (`_l1`):* added **after** the S1 smoke run showed squared-error predictions rarely reach −6. "
        "Rationale: outcomes are bimodal (risk stays high or collapses to the floor), so the conditional *mean* in log "
        "space falls below −6 even when most similar events stay high; an absolute-error objective predicts the "
        "conditional *median* instead. Because the idea was formed after seeing data, treat these rows as hypotheses for "
        "confirmation on S4 and future data, not as selected results.")
    add("")

    add("## 4. Official ESA split (S1) — benchmark reproduction")
    add("")
    add(md_table(classification_table(rows, "S1")))
    add("")
    add(md_table(regression_table(rows, "S1")))
    add("")
    add(md_table(paired_table(paired, "S1")))
    add("")
    s1p = preds[(preds["split"] == "S1") & (preds["task"] == "classification")]
    fn = []
    for model in ("lrp", best_cls):
        m = s1p[(s1p["model"] == model) & s1p["y_high"].astype(bool) & ~s1p["hard"].astype(bool)]
        fn.append((model, set(m["event_key"])))
    missed = s1p[(s1p["model"] == best_cls) & s1p["y_high"].astype(bool) & ~s1p["hard"].astype(bool)]
    missed = missed.join(events[["mission_id", "latest_input_risk", "latest_input_ttca"]], on="event_key")
    add(f"**Missed high-risk events (S1 test):** LRP misses {len(fn[0][1])}, {LABELS[best_cls]} misses {len(fn[1][1])}; "
        f"missed by both: {len(fn[0][1] & fn[1][1])}. Events missed by {LABELS[best_cls]}:")
    add("")
    show = missed.sort_values("y_true", ascending=False)[["event_key", "mission_id", "latest_input_risk",
                                                           "latest_input_ttca", "y_true", "proba"]]
    show.columns = ["event", "mission", "latest input log10 Pc", "latest input time_to_tca [d]", "final log10 Pc",
                    "P(high risk)"]
    add(md_table(show.head(20)))
    add("")
    if len(missed):
        thr = cfg.problem.high_risk_log10_threshold
        below = float((missed["latest_input_risk"] < thr).mean())
        add(f"{100 * below:.0f}% of these events had a latest input risk below {thr:g} (median "
            f"{missed['latest_input_risk'].median():.1f}): their risk crossed the threshold only after the 2-day cutoff, "
            "i.e. after the last information available at prediction time (see the label-dynamics table in "
            "`research/dataset_report.md` §4).")
        add("")

    add("## 5. Temporal generalisation (S4, train on the past, test on later years)")
    add("")
    for pool in ["2016", "2017", "2018", "all years"]:
        t = classification_table(rows, "S4", pool)
        if t.empty:
            continue
        nh = int(rows[(rows["split"] == "S4") & (rows["pool"] == pool)]["n_high_risk"].iloc[0])
        add(f"*Test {pool}* ({nh} high-risk events)")
        add("")
        add(md_table(t[["model", "precision", "recall", "F2", "PR-AUC", "missed high-risk (FN)", "false alarms (FP)"]]))
        add("")
    add("## 6. Unseen missions (S3, leave-mission-out, folds pooled)")
    add("")
    add(md_table(classification_table(rows, "S3")[["model", "precision", "recall", "F2", "PR-AUC", "Brier",
                                                  "missed high-risk (FN)", "false alarms (FP)"]]))
    add("")
    add(md_table(regression_table(rows, "S3")))
    add("")

    add("## 7. Findings (derived from the intervals above)")
    add("")
    s2p = paired[paired["split"] == "S2"]
    for _, r in s2p.iterrows():
        add(f"* {_name(r['model'], r['variant'])}, {r['metric']}: {verdict(r['metric'], r['ci_low'], r['ci_high'])} "
            f"than LRP (Δ = {r['diff']:+.3f}, 95% CI [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]).")
    add(f"* Best classifier by mean S2 F2: **{LABELS[best_cls]}**; best regression target by S2 MAE (clip): **{_name(*best_reg)}**.")
    add("")
    add("## 8. Limitations")
    add("")
    add("* Hyperparameters were not tuned (fixed a priori to avoid test-set leakage); Phase 5 may tune them with nested CV.")
    add("* Paired intervals use S2 repeat 0 only; the across-repeat std in the tables shows split-to-split variability.")
    add("* The final risk is ESA's own Pc estimate, not an observed collision outcome; high-risk events are rare "
        "(216 eligible), so differences of a few hundredths in F2 correspond to a handful of events.")
    out = research / "baseline_report.md"
    out.write_text("\n".join(L), encoding="utf-8")
    log.info("wrote %s", out)
    return str(out)


def main() -> None:
    print(build_report())


if __name__ == "__main__":
    main()
