import { useState } from "react";
import { useNavigate, useSearchParams } from "react-router";
import { api, type EventSummary } from "../api";
import { DataTable } from "../components/DataTable";
import { ErrorBox, inputClass, Loading, PageHeader, RecommendationBadge, secondaryButton } from "../components/ui";
import { fmtInt, fmtInterval, fmtLogPc, fmtNum, fmtPct, SOURCE_LABELS } from "../lib/format";
import { useFetch } from "../lib/useFetch";

const PAGE = 50;
const FILTERS = {
  recommendation: { label: "Recommendation", options: [["", "Any"], ["REVIEW REQUIRED", "Review required"], ["MANOEUVRE", "Manoeuvre"], ["NO-MANOEUVRE", "No manoeuvre"], ["UNSCORED", "Not scored"]] },
  high_risk: { label: "Actual outcome", options: [["", "Any"], ["true", "High risk"], ["false", "Not high risk"]] },
  source: { label: "Source", options: [["", "Any"], ["esa", "ESA (all)"], ["esa_train", "ESA train file"], ["esa_test", "ESA test file"], ["user", "Submitted"]] },
  reviewed: { label: "Reviewed", options: [["", "Any"], ["false", "Not yet"], ["true", "Reviewed"]] },
  sort: { label: "Sort by", options: [["p_high_risk", "P(high risk)"], ["predicted", "Forecast log10 Pc"], ["latest", "Latest input log10 Pc"], ["recent", "Most recent"]] },
} as const;

export default function Events() {
  const [params, setParams] = useSearchParams();
  const navigate = useNavigate();
  const [search, setSearch] = useState(params.get("q") ?? "");
  const page = Math.max(0, Number(params.get("page") ?? 0) || 0);
  const query = {
    recommendation: params.get("recommendation"),
    high_risk: params.get("high_risk"),
    source: params.get("source"),
    reviewed: params.get("reviewed"),
    sort: params.get("sort") ?? "p_high_risk",
    q: params.get("q"),
    limit: PAGE,
    offset: page * PAGE,
  };
  const key = JSON.stringify(query);
  const { data, error, loading, reload } = useFetch(() => api.events(query), key);

  const set = (k: string, v: string) => {
    const next = new URLSearchParams(params);
    if (v) next.set(k, v);
    else next.delete(k);
    if (k !== "page") next.delete("page");
    setParams(next);
  };

  return (
    <div>
      <PageHeader title="Events" subtitle="Every conjunction event with its current recommendation. Select a row for the CDM history, the reasons and the review form." />
      <form
        className="mb-4 flex flex-wrap items-end gap-3"
        onSubmit={(e) => {
          e.preventDefault();
          set("q", search.trim());
        }}
      >
        {Object.entries(FILTERS).map(([k, f]) => (
          <label key={k} className="flex flex-col gap-1 text-xs text-ink-2">
            {f.label}
            <select className={inputClass} value={params.get(k) ?? (k === "sort" ? "p_high_risk" : "")} onChange={(e) => set(k, e.target.value)}>
              {f.options.map(([v, l]) => (
                <option key={v} value={v}>{l}</option>
              ))}
            </select>
          </label>
        ))}
        <label className="flex flex-col gap-1 text-xs text-ink-2">
          Event key or label
          <input className={inputClass} value={search} onChange={(e) => setSearch(e.target.value)} placeholder="e.g. esa:3920" maxLength={64} />
        </label>
        <button type="submit" className={secondaryButton}>Search</button>
      </form>

      {error && <ErrorBox error={error} onRetry={reload} />}
      {!data && !error && <Loading />}
      {data && (
        <div className={`panel overflow-hidden ${loading ? "opacity-60" : ""} transition-opacity`}>
          <div className="overflow-x-auto">
            <DataTable<EventSummary>
              rows={data.items}
              rowKey={(r) => r.id}
              onRowClick={(r) => navigate(`/events/${r.id}`)}
              caption="Events"
              empty="No events match these filters."
              columns={[
                { key: "key", header: "Event", cell: (r) => <div><div className="font-medium">{r.label ?? r.event_key}</div><div className="text-xs text-ink-2">{SOURCE_LABELS[r.source] ?? r.source}{r.mission_id !== null ? ` · mission ${r.mission_id}` : ""}</div></div> },
                { key: "rec", header: "Recommendation", cell: (r) => <RecommendationBadge rec={r.recommendation} /> },
                { key: "p", header: "P(high risk)", numeric: true, cell: (r) => fmtPct(r.p_high_risk) },
                { key: "pred", header: "Forecast log10 Pc", numeric: true, title: "median forecast of the final CDM's log10 Pc", cell: (r) => <div>{fmtNum(r.predicted_log10_pc)}<div className="text-xs text-ink-2">{fmtInterval(r.interval_low, r.interval_high)}</div></div> },
                { key: "latest", header: "Latest input", numeric: true, title: "log10 Pc of the latest CDM issued ≥ 2 days before TCA", cell: (r) => fmtLogPc(r.latest_input_log10_pc) },
                { key: "final", header: "Actual final", numeric: true, title: "log10 Pc of the final CDM (ground truth)", cell: (r) => <div>{fmtLogPc(r.final_log10_pc)}{r.high_risk && <div className="text-xs font-medium">high risk</div>}</div> },
                { key: "cdms", header: "CDMs", numeric: true, title: "inputs / total", cell: (r) => `${r.n_input_cdms} / ${r.n_cdms}` },
                { key: "flags", header: "Flags", cell: (r) => <div className="text-xs text-ink-2">{r.ood ? "out of distribution" : ""}{r.last_review_decision ? `${r.ood ? " · " : ""}reviewed: ${r.last_review_decision}` : ""}</div> },
              ]}
            />
          </div>
          <div className="flex items-center justify-between border-t border-line px-4 py-3 text-sm text-ink-2">
            <span className="tabular">
              {data.total ? `${fmtInt(data.offset + 1)}–${fmtInt(data.offset + data.items.length)} of ${fmtInt(data.total)}` : "0 events"}
            </span>
            <div className="flex gap-2">
              <button type="button" className={secondaryButton} disabled={page === 0} onClick={() => set("page", String(page - 1))}>Previous</button>
              <button type="button" className={secondaryButton} disabled={data.offset + data.items.length >= data.total} onClick={() => set("page", String(page + 1))}>Next</button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
