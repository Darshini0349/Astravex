// Collision Reports: Manoeuvre and Review approaches of the next 48 h, split into a 24 h critical and a 24-48 h warning window.
import { useMemo, useState } from "react";
import { Link } from "react-router";
import type { LiveConjunction, Recommendation } from "../api";
import { ErrorBox, PageHeader, RecommendationBadge } from "../components/ui";
import { countdown, ist, metres, reportUrl, useNow, useReport48 } from "../lib/live";

export type Row = { c: LiveConjunction; rec: Recommendation; pc: number };

export function reportRows(data: ReturnType<typeof useReport48>["data"]): Row[] {
  if (!data) return [];
  return data.buckets
    .filter((b) => b.recommendation !== "NO-MANOEUVRE")
    .flatMap((b) => b.items.map((c, i) => ({ c, rec: b.recommendation, pc: c.pc_estimate ?? b.pc_estimates[i] ?? 0 })))
    .sort((a, b) => Date.parse(a.c.tca_utc) - Date.parse(b.c.tca_utc));
}

export const windowOf = (tcaMs: number, now: number) => (tcaMs - now <= 24 * 3.6e6 ? "CRITICAL" : "WARNING");

export function WindowBadge({ w, large = false }: { w: "CRITICAL" | "WARNING"; large?: boolean }) {
  const color = w === "CRITICAL" ? "var(--status-critical)" : "var(--status-warning)";
  return (
    <span className={`inline-flex rounded-full font-bold tracking-wide ${large ? "px-4 py-1.5 text-base" : "px-2 py-0.5 text-[11px]"}`}
      style={{ color, background: `color-mix(in srgb, ${color} 16%, transparent)`, border: `1px solid ${color}` }}>
      {w}
    </span>
  );
}

export default function Reports() {
  const { data, error } = useReport48(60_000);
  const now = useNow(1000);
  const [tab, setTab] = useState<"CRITICAL" | "WARNING">("CRITICAL");
  const rows = useMemo(() => reportRows(data).filter((r) => Date.parse(r.c.tca_utc) > now), [data, now]);
  const crit = rows.filter((r) => windowOf(Date.parse(r.c.tca_utc), now) === "CRITICAL");
  const warn = rows.filter((r) => windowOf(Date.parse(r.c.tca_utc), now) === "WARNING");
  const shown = tab === "CRITICAL" ? crit : warn;
  return (
    <div className="space-y-5">
      <PageHeader title="Collision Reports" subtitle="One report per Manoeuvre or Review approach predicted in the next 48 hours." />
      <div className="flex flex-wrap gap-2" role="tablist">
        {(["CRITICAL", "WARNING"] as const).map((t) => (
          <button key={t} type="button" role="tab" aria-selected={tab === t} onClick={() => setTab(t)} className={`chip ${tab === t ? "chip-on" : ""}`}>
            <WindowBadge w={t} /> {t === "CRITICAL" ? "within 24 h" : "24 to 48 h"} <span className="tabular text-ink-2">({(t === "CRITICAL" ? crit : warn).length})</span>
          </button>
        ))}
      </div>
      {error ? <ErrorBox error={error} /> : !data ? (
        <div className="panel p-4" role="status" aria-label="Loading the 48 h report">
          <p className="mb-3 text-sm text-ink-2">Screening the next 48 hours…</p>
          {Array.from({ length: 8 }, (_, i) => (
            <div key={i} className="flex animate-pulse items-center gap-4 border-t border-white/5 py-3">
              <span className="h-4 w-2/5 rounded bg-white/10" /><span className="h-4 w-1/5 rounded bg-white/10" /><span className="h-4 w-16 rounded bg-white/10" />
              <span className="ml-auto h-5 w-24 rounded-full bg-white/10" />
            </div>
          ))}
        </div>
      ) : shown.length === 0 ? (
        <p className="panel p-5 text-sm text-ink-2">No Manoeuvre or Review approaches in this window.</p>
      ) : (
        <div className="panel overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="sticky top-0 z-[1] bg-[rgba(8,18,36,0.96)] text-left text-xs text-ink-2">
              <tr><th className="px-4 py-2 font-medium">Satellites</th><th className="px-3 py-2 font-medium">Closest approach (IST)</th><th className="px-3 py-2 font-medium">In</th>
                <th className="px-3 py-2 text-right font-medium">Miss</th><th className="px-3 py-2 font-medium">Recommendation</th><th className="px-4 py-2" /></tr>
            </thead>
            <tbody>
              {shown.map(({ c, rec }) => (
                <tr key={reportUrl(c)} className="border-t border-white/5 transition-colors hover:bg-[rgba(30,143,255,0.07)]">
                  <td className="px-4 py-2 font-medium">{c.name_1} <span className="text-ink-2">×</span> {c.name_2}</td>
                  <td className="tabular px-3 py-2">{ist(c.tca_utc)}</td>
                  <td className="tabular px-3 py-2">{countdown(Date.parse(c.tca_utc) - now)}</td>
                  <td className="tabular px-3 py-2 text-right">{metres(c.min_range_km)}</td>
                  <td className="px-3 py-2"><RecommendationBadge rec={rec} /></td>
                  <td className="px-4 py-2 text-right"><Link to={reportUrl(c)} className="btn btn-primary px-3 py-1 text-xs">View report</Link></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
