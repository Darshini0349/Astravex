"""Generate ``research/uncertainty_report.md`` (+ figures) from the Phase 5 outputs.

Every number is computed from ``data/experiments/phase5/``; example events are chosen by fixed rules, and their full
CDM histories (including CDMs after the cutoff, which the model never sees) come from the ingested raw dump.

Usage::

    python -m ml.explainability.report_phase5
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ml.config import load_config  # noqa: E402
from ml.data_processing.report import C_GRID, C_TEXT2, _style, md_table  # noqa: E402
from ml.decision_policy.policy import NO_MANOEUVRE  # noqa: E402
from ml.explainability.run import OUT_DIR, POLICY_VARIANTS  # noqa: E402
from ml.utils.logging import get_logger  # noqa: E402
from ml.visualisation.risk_history import plot_risk_history  # noqa: E402

log = get_logger(__name__)
C_BAR = "#2a78d6"  # single series -> slot 1
BIN_LABELS = {0: "at floor (≤ −10)", 1: "(−10, −8)", 2: "[−8, −6)", 3: "[−6, −4)", 4: "≥ −4"}
POOL_ORDER = ["official", "r0", "r1", "r2", "r3", "r4", "2016", "2017", "2018", "all years", "pooled"]


def _sorted(df: pd.DataFrame) -> pd.DataFrame:
    key = {p: i for i, p in enumerate(POOL_ORDER)}
    return df.assign(_k=df["split"] + df["pool"].map(lambda p: f"{key.get(p, 99):02d}")).sort_values("_k").drop(
        columns="_k")


def importance_figure(imp: pd.DataFrame, top: int, path) -> None:
    t = imp[imp["target"].str.startswith("classifier")].head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 0.32 * top + 1.2))
    ax.barh(t["feature"], t["mean_abs_shap"], height=0.6, color=C_BAR)
    for y, v in enumerate(t["mean_abs_shap"]):
        ax.text(v, y, f" {v:.2f}", va="center", ha="left", fontsize=8, color=C_TEXT2)
    _style(ax)
    ax.grid(axis="x", color=C_GRID, linewidth=0.8)
    ax.set_xlabel("mean |SHAP| on the classifier's log-odds score")
    ax.set_title(f"Top {top} features of the high-risk classifier (S1 test events)", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def pick_examples(preds: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    """Fixed selection rules on the first pool (S1 when present)."""
    p = preds[(preds["split"] == preds["split"].iloc[0]) & (preds["repeat"] == 0)]
    out = []
    caught = p[p["y_high"] & (p["recommendation"] != NO_MANOEUVRE)]
    if len(caught):
        out.append(("high risk, sent to review", caught.sort_values("p_high_risk").iloc[-1]))
    quiet = p[~p["y_high"] & (p["recommendation"] == NO_MANOEUVRE) & (p["latest"] > -10)]
    if len(quiet):
        out.append(("low risk, correctly dismissed", quiet.sort_values("latest").iloc[-1]))
    missed = p[p["y_high"] & (p["recommendation"] == NO_MANOEUVRE)]
    if len(missed):
        out.append(("high risk, missed", missed.sort_values("y_true").iloc[-1]))
    return out


def examples_figure(cfg, examples: list[tuple[str, pd.Series]], path) -> list[dict]:
    if not examples:
        return []
    keys = [int(r["event_key"]) for _, r in examples]
    raw = pd.read_parquet(cfg.esa_processed_dir / "raw_2015_2019.parquet", columns=["event_id", "time_to_tca", "risk"],
                          filters=[("event_id", "in", keys)])
    fig, axes = plt.subplots(1, len(examples), figsize=(4.6 * len(examples), 3.9), sharey=True)
    axes = np.atleast_1d(axes)
    info = []
    for ax, (title, r) in zip(axes, examples):
        cdms = raw[raw["event_id"] == r["event_key"]].reset_index(drop=True)
        plot_risk_history(ax, cdms, cfg.problem.cutoff_days, cfg.problem.high_risk_log10_threshold,
                          {"point": r["predicted_log10_pc"], "lower": r["interval_low"], "upper": r["interval_high"]},
                          title=f"{title}\nevent {int(r['event_key'])}: {r['recommendation']}",
                          legend=ax is axes[0])
        info.append({"title": title, "event": int(r["event_key"]), "recommendation": r["recommendation"],
                     "p_high_risk": float(r["p_high_risk"]), "interval": [float(r["interval_low"]),
                                                                          float(r["interval_high"])],
                     "final": float(r["y_true"]), "latest": float(r["latest"])})
    for ax in axes[1:]:
        ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return info


def build_report(in_dir=OUT_DIR, out_name: str = "uncertainty_report.md") -> str:
    cfg = load_config()
    preds = pd.read_parquet(in_dir / "predictions.parquet")
    metrics = _sorted(pd.read_parquet(in_dir / "metrics.parquet"))
    policy = pd.read_parquet(in_dir / "policy.parquet")
    imp = pd.read_parquet(in_dir / "importance.parquet")
    meta = json.loads((in_dir / "run_meta.json").read_text(encoding="utf-8"))
    u = meta["config"]
    research = cfg.resolve(cfg.paths.research_dir)
    figs = research / "figures"
    top = int(u["evaluation"]["top_features"])
    importance_figure(imp, top, figs / "phase5_shap_importance.png")
    examples = examples_figure(cfg, pick_examples(preds), figs / "phase5_risk_histories.png")
    alpha = float(u["regression"]["alpha"])
    tau = float(u["policy"]["manoeuvre_threshold_log10"])
    primary = metrics[(metrics["split"] == "S2")].head(1)
    primary_pool = ("S2", primary["pool"].iloc[0]) if len(primary) else (metrics["split"].iloc[0], metrics["pool"].iloc[0])

    L: list[str] = []
    add = L.append
    add("# SW-5 Explainability, Calibration, Uncertainty and Decision Policy (Phase 5)")
    add("")
    add(f"*Auto-generated by `python -m ml.explainability.report_phase5` from `data/experiments/phase5/` ({meta['folds']} "
        f"outer folds, runtime {meta['runtime_s'] / 60:.1f} min). Do not edit by hand.*")
    add("")
    add("## 1. The deployable package")
    add("")
    c, r, o = u["classifier"], u["regression"], u["ood"]
    add("Per outer fold, the complete package (`ml/serving/package.py`) is fitted on the training fold only and applied "
        "to the test fold. `python -m ml.serving.train_final` fits the same package on all eligible events for the API.")
    add("")
    add(f"* **P(high risk):** {c['model']} classifier, {c['calibration']} calibration and an F2-maximising alarm threshold "
        f"from inner {c['inner_folds']}-fold grouped out-of-fold scores (the Phase 3 protocol).")
    add(f"* **Prediction interval:** conformalised quantile regression (LightGBM quantiles {alpha / 2:g} / 0.5 / "
        f"{1 - alpha / 2:g} of the `{r['target']}` target on the clipped scale), conformity scores from "
        f"{r['calibration_folds']}-fold grouped cross-fitting, Mondrian bins on the latest input risk "
        f"(edges {r.get('mondrian_edges')}); risk bins with fewer than {r.get('min_bin_size', 50)} calibration events are "
        f"pooled with their neighbours. Nominal coverage {100 * (1 - alpha):.0f}%. The median is the point prediction.")
    add(f"* **Out-of-distribution check:** {len(o['features'])} physical features outside the training "
        f"[{o['quantiles'][0]:g}, {o['quantiles'][1]:g}] quantile range, or > {100 * o['max_missing_fraction']:.0f}% "
        "missing features.")
    add(f"* **Policy (τ = {tau:g}):** MANOEUVRE if the lower bound ≥ τ; NO-MANOEUVRE if the upper bound < τ; otherwise "
        "REVIEW REQUIRED. Escalations to REVIEW: out-of-distribution input"
        f"{' (on)' if u['policy']['escalate_on_ood'] else ' (off)'}; classifier alarm on an event the interval would "
        f"dismiss{' (on)' if u['policy']['escalate_on_classifier_alarm'] else ' (off)'}.")
    add("")

    add("## 2. Calibration of P(high risk)")
    add("")
    t = metrics[["split", "pool", "n", "n_high_risk", "clf_f2", "clf_pr_auc", "clf_brier", "clf_ece", "lrp_f2"]]
    t.columns = ["split", "pool", "events", "high risk", "F2", "PR-AUC", "Brier", "ECE", "LRP F2"]
    add(md_table(t.round(3)))
    add("")
    add("ECE = count-weighted mean |predicted − observed| over 10 equal-count bins. Reliability diagrams of the same "
        "classifier family are in `research/baseline_report.md`.")
    add("")

    add(f"## 3. Conformal prediction intervals (nominal {100 * (1 - alpha):.0f}%)")
    add("")
    t = metrics[["split", "pool", "coverage", "coverage_high_risk", "coverage_nonfloor", "width_mean", "width_median",
                 "width_high_risk", "oof_coverage"]]
    t.columns = ["split", "pool", "coverage", "coverage (high risk)", "coverage (non-floor)", "mean width [dex]",
                 "median width", "mean width (high risk)", "training OOF coverage"]
    add(md_table(t.round(3)))
    add("")
    pp = preds[(preds["split"] == primary_pool[0]) & ((preds["repeat"] == 0) if primary_pool[0] == "S2" else True)]
    yc = np.maximum(pp["y_true"], float(r["clip"]))
    inside = (pp["interval_low"] <= yc) & (yc <= pp["interval_high"])
    by_bin = pd.DataFrame({"bin": pp["mondrian_bin"], "inside": inside, "high": pp["y_high"],
                           "width": pp["interval_high"] - pp["interval_low"], "q": pp["conformal_q"]})
    tb = by_bin.groupby("bin").agg(events=("inside", "size"), high_risk=("high", "sum"), coverage=("inside", "mean"),
                                   mean_width=("width", "mean"), conformal_q=("q", "mean")).reset_index()
    tb.insert(0, "latest input risk", tb.pop("bin").map(BIN_LABELS))
    add(f"Coverage by Mondrian bin ({primary_pool[0]} {primary_pool[1]}):")
    add("")
    add(md_table(tb.round(3)))
    add("")
    if len(primary):
        cov = float(primary["coverage"].iloc[0])
        add(f"On the exchangeable split (S2) coverage is **{cov:.3f}** against the nominal {1 - alpha:.2f}. S1 (test set "
            "enriched with high-risk events) and S4 (later years) break exchangeability, so their coverage measures "
            "robustness to that shift rather than the conformal guarantee. Coverage on high-risk events is lower because "
            "many of them crossed the threshold only after the cutoff (see the baseline report, §4).")
        add("")

    add("## 4. Point prediction (median) vs LRP")
    add("")
    t = metrics[["split", "pool", "point_mae_clip", "lrp_mae_clip", "point_mse_hr", "lrp_mse_hr",
                 "point_f2_regression", "lrp_f2_regression"]]
    t.columns = ["split", "pool", "MAE clip (median)", "MAE clip (LRP)", "MSE_HR (median)", "MSE_HR (LRP)",
                 "F2 pred ≥ −6 (median)", "F2 (LRP)"]
    add(md_table(t.round(3)))
    add("")
    add("The median of the `delta` target is the Phase 3 exploratory `_l1` idea, which that report asked to confirm on "
        "S4 (later years). A median point prediction rarely exceeds −6 because outcomes are bimodal; the alarm "
        "therefore comes from the calibrated classifier, not from the point prediction.")
    s4 = metrics[(metrics["split"] == "S4") & (metrics["pool"] == "all years")]
    if len(s4):
        s = s4.iloc[0]
        mae_ok, hr_ok = s["point_mae_clip"] < s["lrp_mae_clip"], s["point_mse_hr"] < s["lrp_mse_hr"]
        add(f"**S4 (all years):** MAE on the clipped scale {s['point_mae_clip']:.3f} vs LRP {s['lrp_mae_clip']:.3f} "
            f"({'lower' if mae_ok else 'not lower'}); MSE on high-risk events {s['point_mse_hr']:.3f} vs LRP "
            f"{s['lrp_mse_hr']:.3f} ({'lower' if hr_ok else 'not lower'}). The idea is "
            f"{'confirmed on both' if mae_ok and hr_ok else 'confirmed for the overall error only' if mae_ok else 'not confirmed'}"
            " (point estimates on one temporal split; no interval).")
    add("")

    add("## 5. Decision policy")
    add("")
    cols = ["policy", "n_manoeuvre", "high_risk_in_manoeuvre", "n_review", "high_risk_in_review", "n_no_manoeuvre",
            "missed_high_risk", "false_manoeuvres", "review_rate"]
    names = ["policy", "MANOEUVRE", "…of which high risk", "REVIEW", "…of which high risk", "NO-MANOEUVRE",
             "missed high risk", "false manoeuvres", "review load"]
    for split, pool in dict.fromkeys([primary_pool, ("S1", "official"), ("S4", "all years")]):
        t = policy[(policy["split"] == split) & (policy["pool"] == pool)][cols]
        if t.empty:
            continue
        n_high = int(policy[(policy["split"] == split) & (policy["pool"] == pool)]["n_high_risk"].iloc[0])
        add(f"*{split} {pool}* ({n_high} high-risk events)")
        add("")
        t.columns = names
        add(md_table(t.round(3)))
        add("")
    dep = policy[(policy["policy"] == list(POLICY_VARIANTS)[-1]) & (policy["split"] == primary_pool[0])
                 & (policy["pool"] == primary_pool[1])]
    if len(dep):
        d = dep.iloc[0]
        add(f"With the deployed policy on {primary_pool[0]} {primary_pool[1]}: {int(d['n_manoeuvre'])} MANOEUVRE, "
            f"{int(d['n_review'])} REVIEW REQUIRED ({100 * d['review_rate']:.1f}% of events) and "
            f"{int(d['missed_high_risk'])} of {int(d['n_high_risk'])} high-risk events dismissed without review.")
        if d["n_manoeuvre"] == 0:
            add(f"No event reaches MANOEUVRE: the lower bound of every event's {100 * (1 - alpha):.0f}% interval lies "
                f"below τ, because a sizeable share of events with high latest risk still collapse to the floor. At this "
                "confidence level the policy works as triage (REVIEW vs NO-MANOEUVRE), which is the use NASA CARA "
                "recommends for ML.")
        add("")

    add("## 6. Explanations (TreeSHAP)")
    add("")
    add(f"![SHAP importance](figures/phase5_shap_importance.png)")
    add("")
    fam = imp.groupby(["target", "family"])["mean_abs_shap"].sum().reset_index()
    fam["share"] = fam["mean_abs_shap"] / fam.groupby("target")["mean_abs_shap"].transform("sum")
    fam = fam.pivot(index="family", columns="target", values="share").fillna(0).sort_values(fam["target"].iloc[0],
                                                                                              ascending=False)
    add("Share of total mean |SHAP| by feature family:")
    add("")
    add(md_table(fam.round(3), index=True))
    add("")
    add("Per-event explanations are served by the API (`GET /api/events/{id}`) and shown on the event page of the "
        "dashboard. Contributions explain the classifier's raw log-odds score before calibration (monotone).")
    add("")

    if examples:
        add("## 7. Example risk histories")
        add("")
        add("![risk histories](figures/phase5_risk_histories.png)")
        add("")
        ex = pd.DataFrame(examples)
        ex["interval"] = ex["interval"].map(lambda v: f"[{v[0]:.2f}, {v[1]:.2f}]")
        add(md_table(ex[["title", "event", "latest", "p_high_risk", "interval", "recommendation", "final"]].round(3)))
        add("")
        add("Blue: input CDMs (the only data the model sees). Grey: CDMs issued after the 2-day cutoff. Ring: final CDM "
            "(the target). Orange: predicted final log10 Pc with its interval. Triangles: values below −12, including "
            "the −30 floor.")
        add("")

    add("## 8. Limitations")
    add("")
    add("* The target is ESA's own final Pc estimate, not an observed collision; the policy thresholds the estimate.")
    add("* Conformal coverage is guaranteed only under exchangeability; S1/S4 show what happens under shift.")
    add(f"* α = {alpha:g} is fixed a priori. A larger α narrows intervals and may let events reach MANOEUVRE, at the "
        "price of more missed high-risk events.")
    add("* The OOD check is a range check on a few features; it does not detect every kind of novelty.")
    out = research / out_name
    out.write_text("\n".join(L), encoding="utf-8")
    log.info("wrote %s", out)
    return str(out)


def main() -> None:
    print(build_report())


if __name__ == "__main__":
    main()
