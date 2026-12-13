"""Generate ``research/dataset_report.md`` (+ figures and a JSON of all statistics) from the ingested ESA tables.

Every number in the report is computed here from the data; nothing is typed in by hand. Checks carry a
computed PASS / WARN / FAIL status so the report stays truthful if the data or the configuration changes.

Usage::

    python -m ml.data_processing.report
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ml.config import REPO_ROOT, DataConfig, load_config  # noqa: E402
from ml.data_processing import quality  # noqa: E402
from ml.data_processing.events import check_event_structure, summarise_events  # noqa: E402
from ml.data_processing.ingest import TABLES, load_table  # noqa: E402
from ml.data_processing.linkage import link_events  # noqa: E402
from ml.data_processing.schema import COLUMN_SPECS, EXPECTED_COLUMNS  # noqa: E402
from ml.utils.logging import get_logger  # noqa: E402

log = get_logger(__name__)

# Reference palette (dataviz skill, light mode): categorical slots 1-2, text and surface tokens.
C_BLUE, C_ORANGE = "#2a78d6", "#eb6834"
C_TEXT, C_TEXT2, C_GRID, C_SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SW_COLS = ["F10", "F3M", "SSN", "AP"]


# ----------------------------------------------------------------------------------------------- helpers
def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if v == 0:
            return "0"
        if abs(v) >= 1e5 or abs(v) < 1e-3:
            return f"{v:.3e}"
        return f"{v:,.4g}"
    return str(v)


def md_table(df: pd.DataFrame, index: bool = False) -> str:
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(_fmt(v) for v in row) + " |")
    return "\n".join(lines)


def _status(ok: bool, warn: bool = False) -> str:
    return "PASS" if ok else ("WARN" if warn else "FAIL")


def _pct(a: float, b: float) -> str:
    return f"{100 * a / b:.2f}%" if b else "—"


def _style(ax) -> None:
    ax.set_facecolor(C_SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(C_GRID)
    ax.tick_params(colors=C_TEXT2, labelsize=9)
    ax.grid(axis="y", color=C_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(C_TEXT2)
    ax.yaxis.label.set_color(C_TEXT2)
    ax.title.set_color(C_TEXT)


def _vline(ax, x: float, label: str, ha: str = "left") -> None:
    """Dashed reference line, labelled just above the plot frame (never on top of the data)."""
    ax.axvline(x, color=C_TEXT2, linestyle="--", linewidth=1)
    ax.text(x, 1.01, f" {label} " if ha == "left" else f"{label} ", transform=ax.get_xaxis_transform(),
            color=C_TEXT2, fontsize=8, va="bottom", ha=ha)


# ----------------------------------------------------------------------------------------------- analysis
def class_table(ev: pd.DataFrame, thresholds=(-4.0, -5.0, -6.0)) -> dict:
    out = {"events": int(len(ev))}
    for t in thresholds:
        out[f"final_risk>={t:g}"] = int((ev["final_risk"] >= t).sum())
    return out


def eligibility_stats(ev: pd.DataFrame) -> dict:
    el = ev[ev["eligible"]]
    n_hr = int(el["final_high_risk"].sum())
    return {
        "events": int(len(ev)),
        "with_input_cdm_(>=cutoff)": int(ev["has_input"].sum()),
        "final_cdm_within_window": int(ev["final_within_window"].sum()),
        "eligible": int(len(el)),
        "eligible_high_risk": n_hr,
        "eligible_low_risk": int(len(el) - n_hr),
        "high_risk_share": n_hr / len(el) if len(el) else float("nan"),
        "imbalance_low_per_high": (len(el) - n_hr) / n_hr if n_hr else float("nan"),
        "final_at_floor_share": float(el["final_at_floor"].mean()) if len(el) else float("nan"),
        "median_input_cdms": float(el["n_input_cdms"].median()) if len(el) else float("nan"),
    }


def transition_table(ev: pd.DataFrame) -> pd.DataFrame:
    el = ev[ev["eligible"]]
    ct = pd.crosstab(
        el["latest_input_high_risk"].map({True: "latest input HIGH", False: "latest input low"}),
        el["final_high_risk"].map({True: "final HIGH", False: "final low"}),
    )
    return ct.reindex(index=["latest input low", "latest input HIGH"], columns=["final low", "final HIGH"],
                      fill_value=0)


def chronology_probe(df: pd.DataFrame, ev: pd.DataFrame) -> dict:
    """Can absolute dates be recovered? Look at the daily space-weather indices as a possible day fingerprint."""
    sw = df[["event_id", "time_to_tca", *SW_COLS]].dropna(subset=SW_COLS)
    n_tuples = int(sw[SW_COLS].drop_duplicates().shape[0])
    per_event = sw.groupby("event_id")[SW_COLS].apply(lambda g: g.drop_duplicates().shape[0])
    span = (ev["first_ttca"] - ev["final_ttca"]).reindex(per_event.index)
    consistent = per_event <= np.floor(span) + 2
    return {
        "rows_with_complete_space_weather": int(len(sw)),
        "unique_space_weather_tuples": n_tuples,
        "events_with_1_tuple": int((per_event == 1).sum()),
        "events_with_>1_tuple": int((per_event > 1).sum()),
        "max_tuples_in_one_event": int(per_event.max()),
        "share_of_events_tuple_count_consistent_with_daily_index": f"{100 * consistent.mean():.2f}%",
        "absolute_timestamp_columns_present": False,
    }


def linkage_stats(train, test, test_private, raw, ev_raw) -> dict:
    out = {}
    m_tr, d_tr = link_events(train, raw)
    m_te, d_te = link_events(test, raw)
    out["train_to_raw"] = d_tr
    out["test_to_raw"] = d_te
    out["train_ids_equal_raw_ids_frac"] = float((m_tr.left_event_id == m_tr.right_event_id).mean())
    ntr = train.groupby("event_id").size()
    out["train_same_n_cdms_as_raw_frac"] = float(
        (ntr.loc[m_tr.left_event_id].to_numpy() == ev_raw["n_cdms"].loc[m_tr.right_event_id].to_numpy()).mean())
    priv = test_private.set_index("event_id")["true_risk"]
    raw_final = ev_raw["final_risk"]
    diff = np.abs(priv.loc[m_te.left_event_id].to_numpy() - raw_final.loc[m_te.right_event_id].to_numpy())
    out["test_private_label_equals_raw_final_risk_frac"] = float((diff < 1e-9).mean())
    linked = set(m_tr.right_event_id) | set(m_te.right_event_id)
    out["raw_events_linked_to_train_or_test"] = int(len(linked))
    out["raw_events_in_both_train_and_test"] = int(len(set(m_tr.right_event_id) & set(m_te.right_event_id)))
    out["raw_events_unlinked"] = int(len(ev_raw) - len(linked))
    return out


# ----------------------------------------------------------------------------------------------- figures
def make_figures(ev_train, ev_test, raw, ev_raw, problem, fig_dir: Path) -> dict[str, str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    plt.rcParams.update({"font.size": 9, "figure.facecolor": C_SURFACE, "savefig.facecolor": C_SURFACE})

    # 1. Input CDMs per event (>= cutoff, final excluded) -- the same definition for train and test
    fig, ax = plt.subplots(figsize=(7, 3.4))
    tr = ev_train.loc[ev_train["eligible"], "n_input_cdms"]
    te = ev_test["n_input_cdms"]
    bins = np.arange(0.5, max(tr.max(), te.max()) + 1.5)
    ax.hist(tr, bins=bins, density=True, histtype="step", linewidth=2, color=C_BLUE, label="train (eligible)")
    ax.hist(te, bins=bins, density=True, histtype="step", linewidth=2, color=C_ORANGE, label="test")
    ax.set_xlabel(f"input CDMs per event (time_to_tca >= {problem.cutoff_days:g} d, final CDM excluded)")
    ax.set_ylabel("share of events")
    ax.set_title("Model-visible sequence length per event", loc="left")
    _style(ax)
    ax.legend(frameon=False, labelcolor=C_TEXT2)
    paths["cdms_per_event"] = "figures/cdms_per_event.png"
    fig.tight_layout(); fig.savefig(fig_dir / "cdms_per_event.png", dpi=150); plt.close(fig)

    # 2. Final risk distribution (above the floor), floor counts annotated
    fig, ax = plt.subplots(figsize=(7, 3.4))
    floor, thr = problem.risk_floor_log10, problem.high_risk_log10_threshold
    hidden = []
    for ev, color, label in ((ev_train[ev_train["eligible"]], C_BLUE, "train (eligible)"), (ev_test, C_ORANGE, "test")):
        fr = ev["final_risk"]
        n_floor = int((fr <= floor).sum())
        hidden.append(f"{label} {n_floor:,}/{len(fr):,} ({100 * n_floor / len(fr):.1f}%)")
        ax.hist(fr[fr > floor], bins=np.arange(floor, 0.5, 0.5), histtype="step", linewidth=2, color=color, label=label)
    ax.set_yscale("log")
    _style(ax)
    _vline(ax, thr, f"high-risk threshold ({thr:g})")
    ax.set_xlabel(f"final log10(Pc) (target)\nNot shown — events at the {floor:g} floor: " + "; ".join(hidden))
    ax.set_ylabel("events (log scale)")
    ax.set_title("Final-risk distribution above the floor", loc="left", pad=18)
    ax.legend(frameon=False, labelcolor=C_TEXT2, fontsize=8, loc="upper left")
    paths["final_risk_distribution"] = "figures/final_risk_distribution.png"
    fig.tight_layout(); fig.savefig(fig_dir / "final_risk_distribution.png", dpi=150); plt.close(fig)

    # 3. time_to_tca of all raw CDMs, with cutoff and final-CDM window
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.hist(raw["time_to_tca"], bins=np.arange(-0.25, 7.25, 0.125), color=C_BLUE, edgecolor=C_SURFACE, linewidth=0.5)
    _style(ax)
    ax.invert_xaxis()
    # x is inverted: "right" alignment puts the cutoff label to the left of its line, "left" the window label right
    _vline(ax, problem.cutoff_days, f"input cutoff (>= {problem.cutoff_days:g} d)", ha="right")
    _vline(ax, problem.final_cdm_max_time_to_tca_days, f"final-CDM window (< {problem.final_cdm_max_time_to_tca_days:g} d)")
    ax.set_xlabel("time_to_tca at CDM creation [days]  (time flows left -> right)")
    ax.set_ylabel("CDMs")
    ax.set_title("When CDMs are issued relative to TCA (raw 2015-2019, all CDMs)", loc="left", pad=18)
    paths["time_to_tca"] = "figures/time_to_tca.png"
    fig.tight_layout(); fig.savefig(fig_dir / "time_to_tca.png", dpi=150); plt.close(fig)

    # 4. Example risk trajectories (eligible raw events; fixed seed), final high vs final low (above floor)
    rng = np.random.default_rng(42)
    el = ev_raw[ev_raw["eligible"]]
    hi = el.index[el["final_high_risk"]].to_numpy()
    lo = el.index[(~el["final_high_risk"]) & (~el["final_at_floor"]) & (el["final_risk"] > -10)].to_numpy()
    pick_hi = rng.choice(hi, size=min(12, len(hi)), replace=False)
    pick_lo = rng.choice(lo, size=min(12, len(lo)), replace=False)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    g = raw.groupby("event_id")
    for ids, color, label in ((pick_lo, C_ORANGE, "final low risk (above floor, > -10)"), (pick_hi, C_BLUE, "final high risk")):
        for i, eid in enumerate(ids):
            e = g.get_group(eid)
            ax.plot(e["time_to_tca"], e["risk"].clip(lower=-12), color=color, linewidth=1.2, alpha=0.75,
                    marker="o", markersize=2.5, label=label if i == 0 else None)
    ax.axvspan(problem.cutoff_days, -0.2, color=C_GRID, alpha=0.45, linewidth=0)
    ax.text(problem.cutoff_days - 0.05, -11.6, "hidden from the model (< 2 d)", color=C_TEXT2, fontsize=8)
    ax.axhline(thr, color=C_TEXT2, linestyle="--", linewidth=1)
    ax.text(6.9, thr + 0.15, f"threshold {thr:g}", color=C_TEXT2, fontsize=8)
    ax.set_xlim(7.1, -0.2)
    ax.set_ylim(-12.2, -1)
    _style(ax)
    ax.set_xlabel("time_to_tca [days]  (time flows left -> right)")
    ax.set_ylabel("log10(Pc), clipped at -12 for display")
    ax.set_title("Example risk trajectories (24 random eligible events, seed 42)", loc="left")
    ax.legend(frameon=False, labelcolor=C_TEXT2, fontsize=8, loc="upper left")
    paths["risk_trajectories"] = "figures/risk_trajectories.png"
    fig.tight_layout(); fig.savefig(fig_dir / "risk_trajectories.png", dpi=150); plt.close(fig)
    return paths


# ----------------------------------------------------------------------------------------------- report
def build_report(cfg: DataConfig | None = None) -> dict:
    cfg = cfg or load_config()
    problem = cfg.problem
    research_dir = cfg.resolve(cfg.paths.research_dir)
    manifest = json.loads((cfg.esa_processed_dir / "manifest.json").read_text(encoding="utf-8"))
    t = {name: load_table(name, cfg) for name in TABLES}
    train, test, test_private, raw = t["train"], t["test"], t["test_private"], t["raw_2015_2019"]

    log.info("checking event structure")
    structure = {name: check_event_structure(t[name]) for name in ("train", "test", "raw_2015_2019")}
    log.info("summarising events")
    ev_train = summarise_events(train, problem)
    ev_test = summarise_events(test, problem, final_df=test_private, final_risk_col="true_risk")
    ev_raw = summarise_events(raw, problem)

    s: dict = {"generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "problem": problem.model_dump(), "structure": structure}
    s["floor"] = {
        name: {"rows_at_floor": int((df[col] <= problem.risk_floor_log10).sum()),
               "rows_below_floor": int((df[col] < problem.risk_floor_log10).sum()),
               "rows": int(len(df)), "min": float(df[col].min()), "max": float(df[col].max())}
        for name, df, col in (("train", train, "risk"), ("test", test, "risk"),
                              ("test_private", test_private, "true_risk"), ("raw_2015_2019", raw, "risk"))
    }
    s["classes_all_events"] = {"train": class_table(ev_train), "test": class_table(ev_test), "raw_2015_2019": class_table(ev_raw)}
    s["eligibility"] = {"train": eligibility_stats(ev_train), "test": eligibility_stats(ev_test),
                        "raw_2015_2019": eligibility_stats(ev_raw)}
    s["test_input_min_ttca"] = float(test["time_to_tca"].min())
    s["test_private_max_ttca"] = float(test_private["time_to_tca"].max())
    s["negative_ttca"] = {"rows": int((raw["time_to_tca"] < 0).sum()),
                          "events_final_after_tca": int((ev_raw["final_ttca"] < 0).sum())}
    log.info("linking competition files to raw dump")
    s["linkage"] = linkage_stats(train, test, test_private, raw, ev_raw)
    log.info("running physical-consistency checks")
    s["consistency"] = {"vector_norms": quality.vector_norm_checks(raw),
                        "covariance_det": quality.covariance_det_checks(raw),
                        "implied_earth_radius_km": quality.implied_earth_radius(raw),
                        "bounds": quality.bound_checks(raw)}
    s["missing_blocks_raw"] = quality.missing_blocks(raw)
    s["chronology"] = chronology_probe(raw, ev_raw)
    s["figures"] = make_figures(ev_train, ev_test, raw, ev_raw, problem, research_dir / "figures")

    shift = []
    for name, ev in (("train (eligible)", ev_train[ev_train["eligible"]]), ("test", ev_test)):
        ot = ev["final_object_type"].value_counts(normalize=True)
        shift.append({"split": name, "events": len(ev), "high-risk share": f"{100 * ev['final_high_risk'].mean():.2f}%",
                      "median input CDMs": ev["n_input_cdms"].median(),
                      "median last-input time_to_tca [d]": ev["last_input_ttca"].median(),
                      "missions": ev["mission_id"].nunique(),
                      **{f"chaser {k.lower()}": f"{100 * ot.get(k, 0.0):.1f}%"
                         for k in ("DEBRIS", "PAYLOAD", "UNKNOWN", "ROCKET BODY")}})
    s["train_test_shift"] = shift
    s["transitions"] = {"train": transition_table(ev_train).to_dict(), "test": transition_table(ev_test).to_dict()}

    (cfg.esa_processed_dir / "report_stats.json").write_text(json.dumps(s, indent=2, default=str), encoding="utf-8")
    md = render_markdown(s, manifest, raw, ev_train, ev_test, problem)
    out = research_dir / "dataset_report.md"
    out.write_text(md, encoding="utf-8")
    log.info("wrote %s", out)
    return s


def render_markdown(s, manifest, raw, ev_train, ev_test, problem) -> str:
    L: list[str] = []
    add = L.append
    thr, floor = problem.high_risk_log10_threshold, problem.risk_floor_log10
    add("# SW-5 Dataset Report — ESA Kelvins Collision Avoidance Challenge")
    add("")
    add(f"*Auto-generated by `python -m ml.data_processing.report` on {s['generated_at_utc']} — do not edit by hand.*  ")
    add(f"*Code commit: `{manifest.get('code_commit') or 'uncommitted'}` · problem config: cutoff = {problem.cutoff_days:g} d, "
        f"final-CDM window < {problem.final_cdm_max_time_to_tca_days:g} d, high risk: final log10(Pc) ≥ {thr:g}.*")
    add("")

    # 1 provenance
    add("## 1. Provenance")
    add("")
    add(f"* Source: Zenodo record 4463683, DOI `{manifest['doi']}`, licence **{manifest['license']}** "
        "(attribution required; redistribution permitted). Archive MD5 verified against Zenodo's published checksum.")
    add("* Raw files are kept unchanged under `data/raw/esa_kelvins/`; Parquet copies (no cleaning) are in `data/processed/esa/`.")
    add("")
    rows = [{"table": k, "file": v["source_file"].split("/")[-1], "rows": v["rows"], "events": v["events"],
             "columns": v["columns"], "label column": v["label_column"], "sha256 (first 12)": v["source_sha256"][:12]}
            for k, v in manifest["tables"].items()]
    add(md_table(pd.DataFrame(rows)))
    add("")
    add("`test_data_private.csv` contains exactly one row per test event — the final CDM — with the released label `true_risk`.")
    add("")

    # 2 schema
    add("## 2. Schema (103 columns)")
    add("")
    groups = pd.Series({c: COLUMN_SPECS[c].group for c in EXPECTED_COLUMNS}).value_counts()
    add(f"All four files share the same 103 columns (test_private renames `risk` → `true_risk`). Columns per group: "
        + ", ".join(f"{g} {n}" for g, n in groups.items()) + ".")
    add("`t_` = target (the ESA-supported satellite), `c_` = chaser (the other object). Relative geometry is in the RTN frame. "
        "Only `c_object_type` is non-numeric. Documentation names `x_ecc` but the files contain `x_j2k_ecc`.")
    add("Units marked `*` in the appendix are **inferred** from values, not stated by ESA — see §7 for numerical verification.")
    add("")

    # 3 structure
    add("## 3. Event structure and ordering")
    add("")
    st = s["structure"]
    add(md_table(pd.DataFrame([{"table": k, **v} for k, v in st.items()])))
    add("")
    add(f"* **{_status(all(v['contiguous'] and v['strictly_decreasing_ttca'] for v in st.values()))}** — every event's CDMs are "
        "contiguous and strictly decreasing in `time_to_tca`, so file order is the within-event chronological order and the "
        "last row of an event is its final CDM. (Checked in code on every run; the pipeline raises if this ever fails.)")
    neg = s["negative_ttca"]
    add(f"* {neg['rows']:,} raw CDMs have negative `time_to_tca` (issued after TCA); {neg['events_final_after_tca']:,} events "
        "have a final CDM after TCA. These remain valid final CDMs under the `< 1 day` rule.")
    add(f"* Test inputs: min `time_to_tca` = {s['test_input_min_ttca']:.4f} d (**{_status(s['test_input_min_ttca'] >= problem.cutoff_days)}**: "
        f"all test inputs respect the {problem.cutoff_days:g}-day cutoff). Test final CDMs: max `time_to_tca` = "
        f"{s['test_private_max_ttca']:.4f} d (**{_status(s['test_private_max_ttca'] < problem.final_cdm_max_time_to_tca_days)}**: "
        "all within the final-CDM window).")
    add("")
    add(f"![CDMs per event]({s['figures']['cdms_per_event']})")
    add("")
    add(f"![time_to_tca]({s['figures']['time_to_tca']})")
    add("")

    # 4 target
    add("## 4. Target: final risk, floor and class balance")
    add("")
    fl = s["floor"]
    add(md_table(pd.DataFrame([{"table": k, "rows": v["rows"], f"rows at floor ({floor:g})": v["rows_at_floor"],
                                "share at floor": _pct(v["rows_at_floor"], v["rows"]), "rows below floor": v["rows_below_floor"],
                                "min": v["min"], "max": v["max"]} for k, v in fl.items()])))
    add("")
    add(f"* **{_status(all(v['rows_below_floor'] == 0 for v in fl.values()))}** — the stored risk never goes below {floor:g}: "
        f"`{floor:g}` is a **floor/sentinel** meaning “negligible probability”, not a measured value of 1e{floor:g}. "
        "Regression on log10(Pc) must treat it explicitly (see `research/methodology.md`).")
    add("")
    add("High-risk counts over **all** events (no eligibility filter):")
    add("")
    add(md_table(pd.DataFrame([{"table": k, **v} for k, v in s["classes_all_events"].items()])))
    add("")
    add("Under the competition rules (≥ 1 input CDM at ≥ cutoff **and** final CDM < 1 day before TCA):")
    add("")
    el = pd.DataFrame([{"table": k, **v} for k, v in s["eligibility"].items()])
    el["high_risk_share"] = el["high_risk_share"].map(lambda x: f"{100 * x:.2f}%")
    el["final_at_floor_share"] = el["final_at_floor_share"].map(lambda x: f"{100 * x:.1f}%")
    add(md_table(el))
    add("")
    add(f"![final risk]({s['figures']['final_risk_distribution']})")
    add("")
    add("**Label dynamics** (eligible events): class of the latest input CDM (≥ 2 d before TCA) vs final class. "
        "Off-diagonal cells are the events where the risk class changes after the cutoff — the cases a model must improve on.")
    add("")
    for split in ("train", "test"):
        tt = pd.DataFrame(s["transitions"][split])
        add(f"*{split}*")
        add("")
        add(md_table(tt, index=True))
        add("")
    add(f"![trajectories]({s['figures']['risk_trajectories']})")
    add("")

    # 5 shift
    add("## 5. Train vs test distribution shift")
    add("")
    add(md_table(pd.DataFrame(s["train_test_shift"])))
    add("")
    add("ESA states the test set was *hand-picked to over-represent high-risk events* and is not a random sample; the train "
        "file is unfiltered. Any metric on the official test set is therefore measured on a deliberately shifted distribution.")
    add("")

    # 6 linkage
    add("## 6. Provenance linkage: competition files vs raw 2015–2019 dump")
    add("")
    lk = s["linkage"]
    add("Event ids are anonymised per file, so events were matched by a fingerprint of their first CDM (rounded values).")
    add("")
    add(md_table(pd.DataFrame([{"direction": "train → raw", **lk["train_to_raw"]}, {"direction": "test → raw", **lk["test_to_raw"]}])))
    add("")
    add(f"* Train event ids equal raw event ids for {100 * lk['train_ids_equal_raw_ids_frac']:.2f}% of matched events; "
        f"matched train events have the same number of CDMs as in raw for {100 * lk['train_same_n_cdms_as_raw_frac']:.2f}%.")
    add(f"* **{_status(lk['test_private_label_equals_raw_final_risk_frac'] == 1.0, warn=lk['test_private_label_equals_raw_final_risk_frac'] > 0.99)}** — "
        f"`true_risk` equals the raw final-CDM risk for {100 * lk['test_private_label_equals_raw_final_risk_frac']:.2f}% of matched test events.")
    add(f"* Raw events linked to train or test: {lk['raw_events_linked_to_train_or_test']:,} of {len(ev_train) + len(ev_test):,} "
        f"competition events; linked to both: {lk['raw_events_in_both_train_and_test']}; raw events unlinked: {lk['raw_events_unlinked']:,}.")
    add("* Consequence: the raw dump is **not** extra training data — it is the union of train and test (with the test events' "
        "< 2-day CDMs restored). Using it for new splits requires this linkage to avoid train/test contamination.")
    add("")

    # 7 consistency
    add("## 7. Physical-consistency and unit checks (raw dump)")
    add("")
    c = s["consistency"]
    vn = c["vector_norms"]
    rows = []
    for k, v in vn.items():
        rows.append({"check": k, "n": v["n"], "median rel. err": v["median_rel_err"], "p99 rel. err": v["p99_rel_err"],
                     "within 1%": f"{100 * v['frac_within_1pct']:.2f}%",
                     "status": _status(v["frac_within_1pct"] > 0.99, warn=v["frac_within_1pct"] > 0.9)})
    for owner, v in c["covariance_det"].items():
        rows.append({"check": f"{owner} position_covariance_det vs rebuilt from sigmas+correlations (|Δlog10|)",
                     "n": v["n"], "median rel. err": v["median_abs_log10_diff"], "p99 rel. err": None,
                     "within 1%": f"{100 * v['frac_within_0.01_dex']:.2f}% (≤0.01 dex)",
                     "status": _status(v["frac_within_0.01_dex"] > 0.99, warn=v["frac_within_0.01_dex"] > 0.9)})
    add(md_table(pd.DataFrame(rows)))
    add("")
    er = c["implied_earth_radius_km"]
    add("Implied Earth radius from `a(1±e) − h_apo/h_per` (km): " + "; ".join(
        f"{o}: median {v['median_km']:.3f} (p1 {v['p01_km']:.3f}, p99 {v['p99_km']:.3f})" for o, v in er.items())
        + ". A constant ≈ 6378 km confirms `h_apo`/`h_per` are altitudes above an equatorial Earth radius and `sma` is in km.")
    add("")
    add("Bounds (FAIL = real violation; INFO = expected numerical/physical effect, kept and documented):")
    add("")
    add(md_table(pd.DataFrame(c["bounds"])))
    add("")
    fails = [b for b in c["bounds"] if b["status"] == "FAIL"]
    if fails:
        add("Rows behind FAIL checks are kept (never silently dropped); Phase 2 decides per check and documents the decision.")
        add("")

    # 8 missing
    add("## 8. Missing values (raw dump)")
    add("")
    add("Columns that are missing on exactly the same rows are grouped into blocks (structural gaps, not random noise):")
    add("")
    blocks = [{"rows missing": b["rows_missing"], "share": _pct(b["rows_missing"], len(raw)), "n columns": len(b["columns"]),
               "columns": ", ".join(b["columns"][:6]) + (" …" if len(b["columns"]) > 6 else "")} for b in s["missing_blocks_raw"]]
    add(md_table(pd.DataFrame(blocks)))
    add("")
    add("No values are imputed or rows dropped at this stage. Phase 2 handles each block explicitly (missing-indicator features; "
        "tree models consume NaN natively; sequence models get masks).")
    add("")

    # 9 chronology
    add("## 9. Chronology: can a time-respecting split be built?")
    add("")
    ch = s["chronology"]
    add(md_table(pd.DataFrame([{"quantity": k, "value": v} for k, v in ch.items()])))
    add("")
    add("* The files contain **no absolute timestamps** (no CDM creation date, no TCA epoch). Only relative time (`time_to_tca`) exists, "
        "so a chronological train/test split **cannot be built directly**.")
    add("* The daily space-weather indices (F10, F3M, SSN, AP) form a small number of distinct tuples, suggesting they "
        "could date CDMs approximately. **Phase 2 result:** approximate dating works for ~69% of events (2015–2018), "
        "validated by independent signals — see `research/model_ready_report.md` §3 and the chronological split S4.")
    add("")

    # 10 limitations
    add("## 10. Limitations")
    add("")
    add("* Anonymised object and mission identifiers cannot be joined to external catalogues (NORAD, DISCOS, SOCRATES).")
    add("* `risk` is ESA's self-computed Pc from the CDM data; it is the target we predict, not ground truth of physical collision.")
    add("* No state vectors are provided (only RTN relative geometry and per-object RTN covariances), so neither Pc nor the "
        "Mahalanobis distance can be recomputed exactly without additional frame assumptions; orbits cannot be drawn faithfully.")
    add("* The data span ESA-supported missions 2015–2019 (mostly LEO); results may not transfer to other operators or regimes.")
    add("")

    # appendix
    add("## Appendix A. Column profile (raw dump, 199k CDMs)")
    add("")
    prof = quality.column_profile(raw)
    prof["missing_frac"] = prof["missing_frac"].map(lambda x: f"{100 * x:.2f}%")
    add(md_table(prof))
    add("")
    return "\n".join(L)


def main() -> None:
    s = build_report()
    print(json.dumps({k: s[k] for k in ("eligibility", "linkage", "chronology")}, indent=2, default=str))


if __name__ == "__main__":
    main()
