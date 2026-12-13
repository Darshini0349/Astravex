import { useMemo } from "react";
import type { Contribution } from "../api";
import { fmtDays, fmtLogPc, fmtNum } from "../lib/format";
import { cssVar } from "../lib/theme";
import { DataTable } from "./DataTable";
import { Plot, type Trace } from "./Plot";
import { ChartCard, LegendKey } from "./ui";

const FLOOR = -12; // display floor: lower values (incl. the ESA -30 sentinel) are drawn on it as down-triangles

export interface HistoryPoint {
  time_to_tca: number;
  log10_pc: number | null;
  is_input: boolean;
  is_final: boolean;
}

export interface IntervalForecast {
  point: number | null;
  low: number | null;
  high: number | null;
}

/** CDM risk history against time to TCA, with the planning cutoff, the threshold and the forecast at TCA. */
export function RiskHistoryChart({
  cdms,
  cutoff,
  threshold,
  forecast,
  title = "Risk history",
}: {
  cdms: HistoryPoint[];
  cutoff: number;
  threshold: number;
  forecast?: IntervalForecast | null;
  title?: string;
}) {
  const pts = cdms.filter((c) => c.log10_pc !== null);
  const groups = useMemo(
    () => ({
      input: pts.filter((c) => c.is_input),
      later: pts.filter((c) => !c.is_input && !c.is_final),
      final: pts.filter((c) => c.is_final),
    }),
    [pts],
  );
  const tMax = Math.max(cutoff + 1, ...pts.map((c) => c.time_to_tca)) + 0.3;

  const data = () => {
    const y = (c: HistoryPoint) => Math.max(c.log10_pc as number, FLOOR);
    const sym = (c: HistoryPoint, base: string) => ((c.log10_pc as number) < FLOOR ? "triangle-down" : base);
    const hover = (c: HistoryPoint) => `${fmtLogPc(c.log10_pc)} at ${fmtDays(c.time_to_tca)} before TCA`;
    const ring = { color: cssVar("--surface"), width: 2 };
    const traces: Trace[] = [
      {
        type: "scatter", mode: "lines+markers", name: "Input CDMs (model sees these)",
        x: groups.input.map((c) => c.time_to_tca), y: groups.input.map(y),
        line: { color: cssVar("--series-1"), width: 2 },
        marker: { size: 9, color: cssVar("--series-1"), symbol: groups.input.map((c) => sym(c, "circle")), line: ring },
        text: groups.input.map(hover), hovertemplate: "%{text}<extra>Input CDM</extra>",
      },
      {
        type: "scatter", mode: "markers", name: "Later CDMs (after the cutoff)",
        x: groups.later.map((c) => c.time_to_tca), y: groups.later.map(y),
        marker: { size: 8, color: cssVar("--muted-mark"), symbol: groups.later.map((c) => sym(c, "circle")), line: ring },
        text: groups.later.map(hover), hovertemplate: "%{text}<extra>Later CDM</extra>",
      },
      {
        type: "scatter", mode: "markers", name: "Final CDM (outcome)",
        x: groups.final.map((c) => c.time_to_tca), y: groups.final.map(y),
        marker: { size: 12, color: "rgba(0,0,0,0)", symbol: groups.final.map((c) => sym(c, "circle")), line: { color: cssVar("--ink"), width: 2 } },
        text: groups.final.map(hover), hovertemplate: "%{text}<extra>Final CDM</extra>",
      },
    ];
    if (forecast && forecast.point !== null && forecast.low !== null && forecast.high !== null) {
      traces.push({
        type: "scatter", mode: "markers", name: "Forecast of the final risk (90% interval)",
        x: [0], y: [Math.max(forecast.point, FLOOR)],
        error_y: {
          type: "data", symmetric: false, array: [forecast.high - forecast.point],
          arrayminus: [Math.max(forecast.point, FLOOR) - Math.max(forecast.low, FLOOR)],
          color: cssVar("--series-2"), thickness: 2, width: 8,
        },
        marker: { size: 11, symbol: "diamond", color: cssVar("--series-2"), line: ring },
        hovertemplate: `Forecast ${fmtLogPc(forecast.point)}, interval [${fmtNum(forecast.low)}, ${fmtNum(forecast.high)}]<extra></extra>`,
      });
    }
    return traces;
  };

  const layout = () => ({
    xaxis: { title: { text: "Days before TCA" }, range: [tMax, -0.4], zeroline: false },
    yaxis: { title: { text: "log10 Pc" }, range: [FLOOR - 0.6, 0.3], zeroline: false },
    shapes: [
      { type: "rect", xref: "x", yref: "paper", x0: cutoff, x1: -0.4, y0: 0, y1: 1, fillcolor: cssVar("--neutral-mid"), opacity: 0.5, line: { width: 0 }, layer: "below" },
      { type: "line", xref: "paper", x0: 0, x1: 1, y0: threshold, y1: threshold, line: { color: cssVar("--status-critical"), width: 1, dash: "dash" } },
    ],
    annotations: [
      { x: cutoff, y: 1, xref: "x", yref: "paper", text: `${cutoff} d cutoff`, showarrow: false, xanchor: "left", yanchor: "top", font: { size: 11, color: cssVar("--ink-2") } },
    ],
    margin: { l: 56, r: 16, t: 8, b: 44 },
  });

  const rows = [...cdms].sort((a, b) => b.time_to_tca - a.time_to_tca);
  return (
    <ChartCard
      title={title}
      subtitle={`Each CDM's log10 Pc as issued. The model only uses CDMs issued at least ${cutoff} days before TCA (shaded: after the cutoff). Values below ${fmtNum(FLOOR, 0)} are drawn on the floor as ▼.`}
      legend={
        <>
          <LegendKey color="var(--series-1)" label="Input CDMs" shape="line" />
          {groups.later.length > 0 && <LegendKey color="var(--muted-mark)" label="Later CDMs" shape="dot" />}
          {groups.final.length > 0 && <LegendKey color="var(--ink)" label="Final CDM" shape="ring" />}
          {forecast && <LegendKey color="var(--series-2)" label="Forecast with 90% interval" shape="dot" />}
          <LegendKey color="var(--status-critical)" label={`High-risk threshold (${fmtNum(threshold, 0)})`} shape="dash" />
        </>
      }
      chart={<Plot data={data} layout={layout} height={320} ariaLabel={`${title}: log10 Pc of ${pts.length} CDMs against days before TCA`} />}
      table={
        <DataTable
          rows={rows}
          rowKey={(r, i) => `${r.time_to_tca}-${i}`}
          columns={[
            { key: "t", header: "Days before TCA", numeric: true, cell: (r) => fmtNum(r.time_to_tca, 3) },
            { key: "pc", header: "log10 Pc", numeric: true, cell: (r) => fmtLogPc(r.log10_pc) },
            { key: "role", header: "Role", cell: (r) => (r.is_final ? "Final (outcome)" : r.is_input ? "Input" : "After cutoff") },
          ]}
        />
      }
    />
  );
}

export interface DiffRow {
  key: string;
  label: string;
  diff: number;
  lo: number;
  hi: number;
}

/**
 * Paired differences (model − reference) with their 95% bootstrap intervals, one row per comparison. A filled dot
 * means the interval excludes zero; an open ring means the difference is not distinguishable from zero.
 */
export function DiffChart({
  title,
  subtitle,
  rows,
  metricLabel,
  higherIsBetter,
  digits = 3,
}: {
  title: string;
  subtitle?: string;
  rows: DiffRow[];
  metricLabel: string;
  higherIsBetter: boolean;
  digits?: number;
}) {
  const sig = (r: DiffRow) => r.lo > 0 || r.hi < 0;
  const ordered = [...rows].reverse(); // Plotly lists categories bottom-up: the first row goes on top
  const lo = Math.min(0, ...rows.map((r) => r.lo));
  const hi = Math.max(0, ...rows.map((r) => r.hi));
  const pad = Math.max(hi - lo, 1e-6) * 0.08;

  const data = () => {
    const c = cssVar("--series-1");
    const surface = cssVar("--surface");
    return [
      {
        type: "scatter", mode: "markers",
        x: ordered.map((r) => r.diff), y: ordered.map((r) => r.label),
        error_x: {
          type: "data", symmetric: false,
          array: ordered.map((r) => r.hi - r.diff), arrayminus: ordered.map((r) => r.diff - r.lo),
          color: c, thickness: 2, width: 6,
        },
        marker: { size: 11, color: ordered.map((r) => (sig(r) ? c : surface)), line: { color: ordered.map((r) => (sig(r) ? surface : c)), width: 2 } },
        customdata: ordered.map((r) => [fmtNum(r.lo, digits), fmtNum(r.hi, digits), sig(r) ? "interval excludes 0" : "interval includes 0"]),
        hovertemplate: `%{y}<br>difference %{x:.${digits}f}, 95% interval [%{customdata[0]}, %{customdata[1]}]<br>%{customdata[2]}<extra></extra>`,
      },
    ];
  };
  const layout = () => ({
    xaxis: {
      title: { text: `Difference in ${metricLabel} (model − reference)` },
      range: [lo - pad, hi + pad], zeroline: true, zerolinecolor: cssVar("--ink-2"), zerolinewidth: 1,
    },
    yaxis: { automargin: true, tickfont: { size: 12, color: cssVar("--ink") } },
    margin: { l: 8, r: 16, t: 26, b: 44 },
    annotations: [
      {
        xref: "paper", x: higherIsBetter ? 1 : 0, yref: "paper", y: 1, yanchor: "bottom", xanchor: higherIsBetter ? "right" : "left",
        text: higherIsBetter ? "better →" : "← better", showarrow: false, font: { size: 11, color: cssVar("--ink-2") },
      },
    ],
  });
  return (
    <ChartCard
      title={title}
      subtitle={subtitle}
      legend={
        <>
          <LegendKey color="var(--series-1)" label="95% interval excludes 0" shape="dot" />
          <LegendKey color="var(--series-1)" label="Interval includes 0 (no clear difference)" shape="ring" />
        </>
      }
      chart={
        rows.length ? (
          <Plot data={data} layout={layout} height={Math.max(180, 44 * rows.length + 90)} ariaLabel={`${title}: differences in ${metricLabel} with 95% intervals`} />
        ) : (
          <p className="py-6 text-center text-sm text-ink-2">No comparison for this selection.</p>
        )
      }
      table={
        <DataTable
          rows={rows}
          rowKey={(r) => r.key}
          columns={[
            { key: "c", header: "Comparison", cell: (r) => r.label },
            { key: "d", header: "Difference", numeric: true, cell: (r) => fmtNum(r.diff, digits) },
            { key: "i", header: "95% interval", numeric: true, cell: (r) => `[${fmtNum(r.lo, digits)}, ${fmtNum(r.hi, digits)}]` },
            { key: "s", header: "Reading", cell: (r) => (!sig(r) ? "no clear difference" : (r.diff > 0) === higherIsBetter ? "better than reference" : "worse than reference") },
          ]}
        />
      }
    />
  );
}

/** Top TreeSHAP contributions: diverging bars (red raises the high-risk score, blue lowers it). */
export function ExplanationChart({ contributions, baseValue }: { contributions: Contribution[]; baseValue: number }) {
  const rows = [...contributions].sort((a, b) => Math.abs(a.contribution) - Math.abs(b.contribution));
  const label = (c: Contribution) => (c.description.length > 52 ? `${c.description.slice(0, 50)}…` : c.description);
  const data = () => [
    {
      type: "bar", orientation: "h",
      x: rows.map((c) => c.contribution),
      y: rows.map((c, i) => `${label(c)}${"​".repeat(i)}`),
      marker: { color: rows.map((c) => (c.contribution >= 0 ? cssVar("--series-8") : cssVar("--series-1"))), cornerradius: 4 },
      width: 0.6,
      text: rows.map((c) => `${c.contribution >= 0 ? "+" : "−"}${Math.abs(c.contribution).toFixed(2)}`),
      textposition: "outside", cliponaxis: false,
      textfont: { color: cssVar("--ink-2"), size: 11 },
      customdata: rows.map((c) => [c.feature, c.value === null ? "missing" : fmtNum(c.value, 3)]),
      hovertemplate: "%{customdata[0]} = %{customdata[1]}<br>contribution %{x:.3f}<extra></extra>",
    },
  ];
  const layout = () => ({
    xaxis: { title: { text: "SHAP contribution (log-odds)" }, zeroline: true, zerolinecolor: cssVar("--axis") },
    yaxis: { automargin: true, tickfont: { size: 11, color: cssVar("--ink-2") } },
    margin: { l: 8, r: 40, t: 8, b: 44 },
    bargap: 0.35,
  });
  return (
    <ChartCard
      title="Why this score"
      subtitle={`TreeSHAP contributions of the ${contributions.length} most influential features to the classifier's raw score (base ${fmtNum(baseValue)}). Calibration is monotone, so directions carry over to the probability.`}
      legend={
        <>
          <LegendKey color="var(--series-8)" label="Raises the high-risk score" />
          <LegendKey color="var(--series-1)" label="Lowers it" />
        </>
      }
      chart={<Plot data={data} layout={layout} height={Math.max(260, 34 * rows.length + 70)} ariaLabel="Feature contributions to the high-risk score" />}
      table={
        <DataTable
          rows={[...rows].reverse()}
          rowKey={(r) => r.feature}
          columns={[
            { key: "f", header: "Feature", cell: (r) => <span title={r.feature}>{r.description}</span> },
            { key: "v", header: "Value", numeric: true, cell: (r) => (r.value === null ? "missing" : fmtNum(r.value, 3)) },
            { key: "c", header: "Contribution", numeric: true, cell: (r) => fmtNum(r.contribution, 3) },
          ]}
        />
      }
    />
  );
}
