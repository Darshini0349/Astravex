import { useEffect, useRef, useState } from "react";
import { cssVar, useResolvedTheme } from "../lib/theme";

// Plotly is large: it is loaded on first use and shared by every chart.
type PlotlyLib = (typeof import("plotly.js-dist-min"))["default"];
let plotly: Promise<PlotlyLib> | null = null;
const loadPlotly = () => (plotly ??= import("plotly.js-dist-min").then((m) => m.default));

export type Trace = Record<string, unknown>;
export type Layout = Record<string, unknown>;

/** Chart chrome from the colour roles: hairline solid grid, recessive axes, text in ink tokens. */
export function chrome(): Layout {
  const ink2 = cssVar("--ink-2");
  const axis = (extra: Layout = {}) => ({
    gridcolor: cssVar("--grid"),
    gridwidth: 1,
    linecolor: cssVar("--axis"),
    zerolinecolor: cssVar("--axis"),
    tickfont: { color: ink2, size: 11 },
    title: { font: { color: ink2, size: 12 } },
    automargin: true,
    ...extra,
  });
  return {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: 'Inter, "Segoe UI Variable Text", "Segoe UI", system-ui, -apple-system, sans-serif', color: cssVar("--ink"), size: 12 },
    margin: { l: 56, r: 16, t: 8, b: 44 },
    xaxis: axis(),
    yaxis: axis(),
    legend: { orientation: "h", x: 0, y: 1.02, yanchor: "bottom", font: { color: ink2, size: 12 } },
    hoverlabel: { bgcolor: cssVar("--surface-2"), bordercolor: cssVar("--series-1"), font: { color: cssVar("--ink"), size: 12 } },
    showlegend: false,
  };
}

function merge(base: Layout, extra: Layout): Layout {
  const out: Layout = { ...base };
  for (const [k, v] of Object.entries(extra)) {
    const b = base[k];
    out[k] = v && typeof v === "object" && !Array.isArray(v) && b && typeof b === "object" ? merge(b as Layout, v as Layout) : v;
  }
  return out;
}

interface Props {
  data: Trace[] | ((theme: "light" | "dark") => Trace[]);
  layout?: Layout | ((theme: "light" | "dark") => Layout);
  height?: number;
  ariaLabel: string;
}

export function Plot({ data, layout, height = 300, ariaLabel }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const theme = useResolvedTheme();
  const [failed, setFailed] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    loadPlotly()
      .then((P) => {
        if (!alive || !ref.current) return;
        const traces = typeof data === "function" ? data(theme) : data;
        const extra = typeof layout === "function" ? layout(theme) : (layout ?? {});
        return P.react(ref.current, traces, merge(chrome(), { ...extra, height }), {
          displayModeBar: false,
          responsive: true,
        });
      })
      .catch((e: unknown) => alive && setFailed(e instanceof Error ? e.message : String(e)));
    return () => {
      alive = false;
    };
  }, [data, layout, height, theme]);

  useEffect(() => {
    const el = ref.current;
    return () => {
      if (el) loadPlotly().then((P) => P.purge(el));
    };
  }, []);

  if (failed) return <p className="text-sm text-ink-2">Chart unavailable: {failed}</p>;
  return <div ref={ref} role="img" aria-label={ariaLabel} style={{ minHeight: height }} />;
}
