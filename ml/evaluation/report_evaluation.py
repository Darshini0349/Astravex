"""One evaluation report with every metric of the methodology, read from the saved Phase 3-5 results.

Nothing is retrained: the numbers come from data/experiments/phase{3,4,5}. Writes research/evaluation_report.md.
Run: python -m ml.evaluation.report_evaluation
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.evaluation.metrics import reliability_curve

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "data" / "experiments"
OUT = ROOT / "research" / "evaluation_report.md"
WEB_COPY = ROOT / "frontend" / "src" / "content" / "evaluation_report.md"  # the website renders this copy

NAMES = {"lrp": "LRP (latest risk, ESA baseline)", "lrp_calibrated": "LRP, calibrated", "logistic_regression": "Logistic regression",
         "random_forest": "Random forest", "lightgbm": "LightGBM", "gru": "GRU", "lstm": "LSTM", "tcn": "TCN"}
SPLITS = {"S1": "S1 · official ESA test (2,167 events, 150 high-risk)", "S2": "S2 · grouped CV (10,460 events, 216 high-risk)",
          "S3": "S3 · leave-mission-out", "S4": "S4 · chronological (inferred dates)"}


def f(x, d=3):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def pct(x):
    return "—" if x is None or not np.isfinite(x) else f"{100 * x:.1f}%"


def table(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows])


def pick(m: pd.DataFrame, split: str) -> pd.DataFrame:
    """One row per model/variant: the official or pooled result where it exists, else the mean over folds/repeats."""
    s = m[m.split == split]
    for pool in ("official", "pooled", "all years"):
        if (s.pool == pool).any():
            return s[s.pool == pool]
    num = s.select_dtypes("number").columns
    return s.groupby(["task", "model", "variant"], as_index=False)[list(num)].mean()


ORDER = ["lrp", "lrp_calibrated", "logistic_regression", "random_forest", "lightgbm", "gru", "lstm", "tcn"]
VORDER = ["none", "raw", "clip", "delta", "clip_l1", "delta_l1"]


def ordered(d: pd.DataFrame) -> pd.DataFrame:
    return d.assign(_m=d.model.map(ORDER.index), _v=d.variant.map(VORDER.index)).sort_values(["_m", "_v"])


def accuracy(r) -> float:
    n = r.tp + r.fp + r.fn + r.tn
    return (r.tp + r.tn) / n if n else float("nan")


def main() -> None:
    m3 = pd.read_parquet(EXP / "phase3" / "metrics.parquet")
    m4 = pd.read_parquet(EXP / "phase4" / "metrics.parquet")
    m5 = pd.read_parquet(EXP / "phase5" / "metrics.parquet")
    pol = pd.read_parquet(EXP / "phase5" / "policy.parquet")
    p5 = pd.read_parquet(EXP / "phase5" / "predictions.parquet")
    meta3 = json.loads((EXP / "phase3" / "run_meta.json").read_text(encoding="utf-8"))
    deployed = (ROOT / "ml" / "saved_models" / "LATEST").read_text(encoding="utf-8").strip()

    L: list[str] = []
    w = L.append
    w("# SW-5 Evaluation report")
    w("")
    w("Every metric named in `research/methodology.md` §5, in one place. All numbers are read from the saved experiment results")
    w(f"(`data/experiments/phase3`, `phase4`, `phase5`) by `ml/evaluation/report_evaluation.py`; nothing was retrained. Deployed package: `{deployed}`.")
    w("")
    w("High-risk class: final log10 Pc ≥ −6. Models: LRP (ESA's latest-risk baseline), logistic regression, random forest, LightGBM (Phase 3);")
    w("GRU, LSTM, TCN (Phase 4); calibrated LightGBM with conformal intervals and the decision policy (Phase 5).")
    w("")

    # 1 targets
    w("## 1. Two targets")
    w("")
    w(table(["", "Definition", "Notes"], [
        ["**Task 1 · Regression**", "Final log10 Pc of the last CDM", "ESA's −30 value means \"Pc ≈ 0\" (41% of CDMs, ≈ 80% of eligible final targets). "
         f"Evaluated on the clipped scale max(y, {meta3['config']['regression']['clip_eval']:.0f}); the deployed model predicts the `delta` target"],
        ["**Task 2 · Classification**", "High risk if final Pc ≥ 10⁻⁶", "Threshold from the ESA Kelvins challenge (Uriot et al. 2021); configurable"],
    ]))
    w("")

    # 2 splits
    w("## 2. Splits")
    w("")
    rows = []
    for s, desc in [("S1", "Official ESA train/test split, reproduced: train 8,293 (66 high-risk) → test 2,167 (150 high-risk)"),
                    ("S2", "Repeated stratified **group** K-fold, grouped by probable same-chaser event clusters (5 folds; 5 repeats used)"),
                    ("S3", "Leave-mission-out: GroupKFold on mission id, 5 folds over 19 missions"),
                    ("S4", "Chronological expanding window on events with validated *inferred* dates (test years 2016-2018)")]:
        c = m3[(m3.split == s) & (m3.task == "classification") & (m3.model == "lrp")]
        if s == "S2":
            n_txt = f"{int(c[c.pool == 'r0'].n.iloc[0]):,} per repeat ({int(c[c.pool == 'r0'].n_high_risk.iloc[0])} high-risk)"
        elif s == "S4":
            a = c[c.pool == "all years"].iloc[0]
            n_txt = f"{int(a.n):,} ({int(a.n_high_risk)} high-risk)"
        else:
            n_txt = f"{int(c.n.sum() if s == 'S3' else c.n.iloc[0]):,} ({int(c.n_high_risk.sum() if s == 'S3' else c.n_high_risk.iloc[0])} high-risk)"
        rows.append([s, desc, n_txt])
    w(table(["Split", "How", "Events evaluated"], rows))
    w("")
    w("The ESA files are anonymised: they hold no CDM creation date or TCA epoch, only time-to-TCA. A true chronological split is")
    w("therefore impossible; S4 uses dates inferred from the data and is reported as a secondary check only. S2 is the primary comparison.")
    w("")

    # 3 classification
    w("## 3. Classification")
    w("")
    for s in ("S1", "S2"):
        c3 = pick(m3, s)
        c3 = c3[c3.task == "classification"]
        c4 = pick(m4, s)
        c4 = c4[(c4.task == "classification") & (c4.model != "lrp") & (c4.model != "lightgbm")]
        rows = []
        for _, r in ordered(pd.concat([c3, c4])).iterrows():
            rows.append([NAMES[r.model], f(r.precision), f(r.recall), f(r.f1), f"**{f(r.f2)}**", f(r.pr_auc), f(r.roc_auc),
                         f(r.get("brier", np.nan), 4), pct(accuracy(r)), f"{int(r.tp)}", f"{int(r.fp)}", f"{int(r.fn)}"])
        w(f"**{SPLITS[s]}**" + (" (Phase 4 networks: repeat r0 only)" if s == "S2" else ""))
        w("")
        w(table(["Model", "Precision", "Recall", "F1", "F2", "PR-AUC", "ROC-AUC", "Brier", "Accuracy", "TP", "FP", "FN"], rows))
        w("")
    w("F2 weights recall 4× more than precision: a missed high-risk event costs more than a false alarm. Brier is shown only for")
    w("probabilities (plain LRP is a score, not a probability). S2: Phase 3 rows are the mean over 5 repeats (TP/FP/FN rounded); the networks were run on repeat r0 only.")
    w("")

    # calibration
    w("### Calibration (deployed LightGBM, isotonic)")
    w("")
    rows = []
    for _, r in m5[m5.split.isin(["S1", "S2"])].iterrows():
        rows.append([r.split, f(r.clf_brier, 4), f(r.clf_ece, 4), f(r.clf_f2), f(r.clf_pr_auc)])
    w(table(["Split", "Brier", "ECE (expected calibration error)", "F2", "PR-AUC"], rows))
    w("")
    s1 = p5[p5.split == "S1"]
    rc = reliability_curve(s1.y_high.to_numpy(bool), s1.p_high_risk.to_numpy(float), n_bins=10)
    w("Calibration curve, S1 test (equal-count bins; isotonic calibration produces few distinct values, so bins merge; "
      "a perfectly calibrated model has observed ≈ predicted):")
    w("")
    w(table(["Bin", "Mean predicted P(high risk)", "Observed high-risk rate", "Events"],
            [[str(i + 1), f(mp, 4), f(fp_, 4), f"{n:,}"] for i, (mp, fp_, n) in enumerate(zip(rc["mean_predicted"], rc["fraction_positive"], rc["count"]))]))
    w("")

    # 4 regression
    w("## 4. Regression (log10 Pc, clipped at −10)")
    w("")
    for s in ("S1", "S2"):
        r3 = pick(m3, s)
        r3 = r3[r3.task == "regression"]
        r4 = pick(m4, s)
        r4 = r4[(r4.task == "regression") & ~r4.model.isin(["lrp", "lightgbm"])]
        rows = []
        for _, r in ordered(pd.concat([r3, r4])).iterrows():
            v = "" if r.variant == "none" else f" [{r.variant}]"
            rows.append([NAMES[r.model] + v, f(r.mae_clip), f(r.rmse_clip), f(r.mae_clip_nonfloor), f(r.mae_high_risk), f(r.mae_raw, 2)])
        w(f"**{SPLITS[s]}**")
        w("")
        w(table(["Model [target]", "MAE", "RMSE", "MAE non-floor", "MAE high-risk", "MAE raw scale"], rows))
        w("")
    w("`raw`: final log10 Pc; `clip`: max(y, −10); `delta`: clipped final minus clipped latest input; `_l1`: trained with absolute error. "
      "The raw-scale MAE is dominated by the −30 floor and is shown only for completeness.")
    w("")

    # 5 operational
    w("## 5. Operational (decision policy, Phase 5)")
    w("")
    for s in ("S1", "S2"):
        p = pol[(pol.split == s)]
        rows = []
        for _, r in p.iterrows():
            false_alarms = int(r.false_manoeuvres) + int(r.n_review - r.high_risk_in_review)
            rows.append([r.policy, f"{int(r.n_manoeuvre):,}", f"{int(r.n_review):,}", pct(r.review_rate), f"{int(r.n_no_manoeuvre):,}",
                         f"**{int(r.missed_high_risk)}** ({pct(r.missed_high_risk_rate)})", f"{false_alarms:,}"])
        w(f"**{SPLITS[s]}**" + (" (repeat r0)" if s == "S2" else ""))
        w("")
        w(table(["Policy", "MANOEUVRE", "REVIEW", "REVIEW rate", "NO-MANOEUVRE", "Missed high-risk", "False alarms*"], rows))
        w("")
    w("\\* Low-risk events flagged MANOEUVRE or REVIEW. The deployed policy (interval + OOD + alarm) misses the fewest high-risk events "
      "at the cost of an 8–12% review load.")
    w("")

    # 6 ESA score
    w("## 6. ESA score (competition loss = MSE_HR ÷ F2)")
    w("")
    rows = []
    for s in ("S1", "S2"):
        r3 = pick(m3, s)
        r3 = r3[r3.task == "regression"]
        r4 = pick(m4, s)
        r4 = r4[(r4.task == "regression") & ~r4.model.isin(["lrp", "lightgbm"])]
        for _, r in ordered(pd.concat([r3, r4])).iterrows():
            v = "" if r.variant == "none" else f" [{r.variant}]"
            rows.append([s, NAMES[r.model] + v, f(r.mse_hr), f(r.f2_regression), "**∞** (F2 = 0)" if not np.isfinite(r.competition_loss) else f"**{f(r.competition_loss)}**"])
    w(table(["Split", "Model [target]", "MSE on high-risk events", "F2 (pred ≥ −6)", "Loss (lower is better)"], rows))
    w("")
    w("Predictions below −6 are clipped to −6.001 before scoring, as in the challenge. Our implementation reproduces the published LRP")
    w("score of 0.694 on the official test set (`tests/test_metrics.py`). Regression models trained on squared error rarely predict ≥ −6,")
    w("so their F2 and loss are poor: that is why the deployed system separates the regression estimate from the calibrated classifier.")
    w("")

    # 7 accuracy
    w("## 7. Why never accuracy alone")
    w("")
    s1 = pick(m3, "S1")
    lrp = s1[(s1.task == "classification") & (s1.model == "lrp")].iloc[0]
    n, pos = int(lrp.n), int(lrp.n_high_risk)
    w(f"On the S1 test set only {pos} of {n:,} events ({100 * pos / n:.1f}%) are high risk. A model that always says \"low risk\" scores "
      f"**{100 * (n - pos) / n:.1f}% accuracy** while missing every one of the {pos} dangerous events (recall 0, F2 0). "
      "Accuracy is therefore shown in §3 only next to recall, F2 and PR-AUC; it is never used to choose a model.")
    w("")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    WEB_COPY.parent.mkdir(parents=True, exist_ok=True)
    WEB_COPY.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
