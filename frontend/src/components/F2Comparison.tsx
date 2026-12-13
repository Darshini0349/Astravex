// F2 of every model's high-risk alarm, side by side, from the saved Phase 3-4 results (/api/reports/metrics).
// Same numbers as research/evaluation_report.md §3: official test as is; grouped CV = mean over the repeats that exist.
import { useState } from "react";
import { api, type Row } from "../api";
import { fmtNum, fmtPct } from "../lib/format";
import { cssVar } from "../lib/theme";
import { useFetch } from "../lib/useFetch";
import { ChartCard, ErrorBox, inputClass, Loading } from "./ui";
import { DataTable } from "./DataTable";
import { Plot } from "./Plot";

const MODELS: [string, string, string][] = [
  ["lrp", "LRP (ESA baseline)", "Baseline"],
  ["lrp_calibrated", "LRP, calibrated", "Baseline"],
  ["logistic_regression", "Logistic regression", "Tabular ML"],
  ["random_forest", "Random forest", "Tabular ML"],
  ["lightgbm", "LightGBM (deployed)", "Tabular ML"],
  ["gru", "GRU", "Deep learning"],
  ["lstm", "LSTM", "Deep learning"],
  ["tcn", "TCN", "Deep learning"],
];
const SPLITS: Record<string, string> = { S1: "Official ESA test (2,167 events, 150 high-risk)", S2: "Grouped CV (10,460 events, 216 high-risk)" };
const KEYS = ["f2", "f1", "precision", "recall", "pr_auc", "roc_auc", "brier", "tp", "fp", "fn"] as const;
export type Res = { model: string; label: string; kind: string } & Record<(typeof KEYS)[number], number | null>;

export function results(rows: Row[], split: string): Res[] {
  return MODELS.flatMap(([model, label, kind]) => {
    const own = rows.filter((r) => r.split === split && r.task === "classification" && r.model === model);
    if (!own.length) return [];
    const use = split === "S1" ? own.filter((r) => r.pool === "official") : own;
    const mean = (k: string) => {
      const v = use.map((r) => r[k]).filter((x): x is number => typeof x === "number");
      return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
    };
    return [{ model, label, kind, ...Object.fromEntries(KEYS.map((k) => [k, mean(k)])) } as Res];
  });
}

export function F2Comparison() {
  const rep = useFetch(api.reports, "reports");
  const [split, setSplit] = useState("S1");
  if (rep.error) return <ErrorBox error={rep.error} onRetry={rep.reload} />;
  if (!rep.data) return <Loading />;
  const p3 = rep.data.phases.phase3?.metrics ?? [];
  // the networks come from Phase 4; LRP and LightGBM are taken from Phase 3 (the full protocol)
  const p4 = (rep.data.phases.phase4?.metrics ?? []).filter((r) => !["lrp", "lightgbm"].includes(String(r.model)));
  const res = results([...p3, ...p4], split);
  if (!res.length) return null;
  const sorted = [...res].sort((a, b) => (a.f2 ?? 0) - (b.f2 ?? 0));
  const lrp = res.find((r) => r.model === "lrp")?.f2 ?? null;
  const best = [...res].sort((a, b) => (b.f2 ?? 0) - (a.f2 ?? 0))[0];
  const bestRank = [...res].sort((a, b) => (b.pr_auc ?? 0) - (a.pr_auc ?? 0))[0];
  const colour = (r: Res) => (r.model === "lightgbm" ? cssVar("--series-1") : r.kind === "Baseline" ? cssVar("--ink-2") : r.kind === "Deep learning" ? cssVar("--series-3") : cssVar("--series-2"));

  const data = () => [{
    type: "bar", orientation: "h",
    x: sorted.map((r) => r.f2),
    y: sorted.map((r) => r.label),
    marker: { color: sorted.map(colour), cornerradius: 4 },
    width: 0.62,
    text: sorted.map((r) => fmtNum(r.f2, 3)),
    textposition: "outside",
    textfont: { color: cssVar("--ink"), size: 12 },
    cliponaxis: false,
    customdata: sorted.map((r) => [r.kind, fmtPct(r.recall, 1), fmtPct(r.precision, 1), r.fn ?? 0]),
    hovertemplate: "<b>%{y}</b> · %{customdata[0]}<br>F2 %{x:.3f}<br>recall %{customdata[1]} · precision %{customdata[2]}<br>missed high-risk %{customdata[3]:.0f}<extra></extra>",
  }];
  const layout = () => ({
    xaxis: { title: { text: "F2 of the high-risk alarm (higher is better)" }, range: [0, 1], dtick: 0.2 },
    yaxis: { automargin: true },
    margin: { l: 8, r: 40, t: 8, b: 44 },
    shapes: lrp === null ? [] : [{ type: "line", x0: lrp, x1: lrp, yref: "paper", y0: 0, y1: 1, line: { color: cssVar("--ink-2"), dash: "dash", width: 1.5 } }],
    annotations: lrp === null ? [] : [{ x: lrp, yref: "paper", y: 1.02, text: "ESA baseline", showarrow: false, font: { size: 11, color: cssVar("--ink-2") }, yanchor: "bottom" }],
  });
  const n = (v: number | null, d = 3) => fmtNum(v, d);
  return (
    <ChartCard
      title="F2 score: all models compared"
      subtitle={
        <span className="flex flex-wrap items-center gap-3">
          <span>F2 counts recall 4× more than precision, because a missed high-risk event costs more than a false alarm.</span>
          <select className={inputClass} value={split} onChange={(e) => setSplit(e.target.value)} aria-label="Evaluation split">
            {Object.entries(SPLITS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select>
        </span>
      }
      legend={
        <span className="flex flex-wrap gap-4 text-xs text-ink-2">
          {[["--ink-2", "Baseline"], ["--series-2", "Tabular ML"], ["--series-1", "LightGBM (deployed)"], ["--series-3", "Deep learning"]].map(([c, l]) => (
            <span key={l} className="inline-flex items-center gap-1.5"><i className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: `var(${c})` }} />{l}</span>
          ))}
        </span>
      }
      chart={
        <div>
          <Plot data={data} layout={layout} height={Math.max(300, 40 * sorted.length + 70)} ariaLabel={`F2 of ${sorted.length} models on the ${SPLITS[split]}`} />
          <p className="mt-2 text-sm text-ink-2">
            <strong className="text-ink">Result:</strong> best F2 here is <strong className="text-ink">{best.label}</strong> ({n(best.f2)}); the ESA baseline scores {n(lrp)}.
            Best at ranking risk (PR-AUC) is <strong className="text-ink">{bestRank.label}</strong> ({n(bestRank.pr_auc)}).
            {" "}The deep-learning models score lowest on both. LightGBM is deployed because it ranks risk well, gives calibrated probabilities and quantile
            intervals for the review policy, which misses the fewest high-risk events overall.
          </p>
        </div>
      }
      table={
        <DataTable
          rows={[...res].sort((a, b) => (b.f2 ?? 0) - (a.f2 ?? 0))}
          rowKey={(r) => r.model}
          columns={[
            { key: "m", header: "Model", cell: (r) => r.label },
            { key: "k", header: "Type", cell: (r) => r.kind },
            { key: "f2", header: "F2", numeric: true, cell: (r) => <strong>{n(r.f2)}</strong> },
            { key: "f1", header: "F1", numeric: true, cell: (r) => n(r.f1) },
            { key: "re", header: "Recall", numeric: true, cell: (r) => fmtPct(r.recall, 1) },
            { key: "pr", header: "Precision", numeric: true, cell: (r) => fmtPct(r.precision, 1) },
            { key: "auc", header: "PR-AUC", numeric: true, cell: (r) => n(r.pr_auc) },
            { key: "roc", header: "ROC-AUC", numeric: true, cell: (r) => n(r.roc_auc) },
            { key: "b", header: "Brier", numeric: true, cell: (r) => (r.brier === null ? "—" : n(r.brier, 4)) },
            { key: "fn", header: "Missed", numeric: true, cell: (r) => fmtNum(r.fn, 0) },
            { key: "fp", header: "False alarms", numeric: true, cell: (r) => fmtNum(r.fp, 0) },
          ]}
        />
      }
    />
  );
}
