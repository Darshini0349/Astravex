// Alerts: every close approach of the next 48 h that needs action or a look; click one for why.
import { PreviewButton, specFromConj } from "../components/CollisionPreview";
import { useMemo, useState } from "react";
import { Link } from "react-router";
import type { LiveConjunction, Recommendation } from "../api";
import { AlertCard, AlertCardSkeleton } from "../components/AlertCard";
import { ErrorBox, PageHeader, RecommendationBadge } from "../components/ui";
import { fmtInt } from "../lib/format";
import { COVARIANCE_TIP, countdown, reportUrl, metres, plainReasons, timeUtc, useNow, useReport48 } from "../lib/live";

type Filter = "MANOEUVRE" | "REVIEW REQUIRED" | "ALL";
const FILTERS: [Filter, string][] = [["MANOEUVRE", "Manoeuvre"], ["REVIEW REQUIRED", "Review"], ["ALL", "All"]];
const PAGE = 60;
type Sort = "soon" | "miss" | "pc";
const SORTS: [Sort, string][] = [["soon", "Soonest first"], ["miss", "Closest miss"], ["pc", "Highest probability"]];
interface Row { c: LiveConjunction; rec: Recommendation; pc: number }
const key = (c: LiveConjunction) => `${c.norad_id_1}-${c.norad_id_2}-${c.tca_utc}`;
const oneIn = (pc: number) => (pc > 0 ? `1 in ${Math.round(1 / pc).toLocaleString()}` : "below 1 in 10¹²");

function Detail({ row, now, onClose }: { row: Row; now: number; onClose: () => void }) {
  const { c, rec, pc } = row;
  const why = plainReasons(c.ai_reasons);
  return (
    <aside className="panel sticky top-4 p-5" aria-label="Alert details">
      <div className="flex items-start justify-between gap-2">
        <RecommendationBadge rec={rec} large />
        <button type="button" onClick={onClose} className="text-xs underline">Close</button>
      </div>
      <h2 className="mt-3 text-base font-semibold"><Link to={`/satellite/${c.norad_id_1}`} className="hover:underline">{c.name_1}</Link> × <Link to={`/satellite/${c.norad_id_2}`} className="hover:underline">{c.name_2}</Link></h2>
      <p className="tabular text-sm text-ink-2">{timeUtc(c.tca_utc)} · {countdown(Date.parse(c.tca_utc) - now)} · miss {metres(c.min_range_km)}</p>
      {why.length > 0 && (
        <>
          <h3 className="mt-4 text-sm font-semibold">Why</h3>
          <ul className="mt-1 list-disc pl-5 text-sm">{why.map((w) => <li key={w}>{w}</li>)}</ul>
        </>
      )}
      <dl className="mt-4 grid grid-cols-2 gap-3 text-sm">
        <div>
          <dt className="text-xs text-ink-2">Physics Pc <span className="cursor-help" title={COVARIANCE_TIP}>ⓘ</span></dt>
          <dd className="tabular font-semibold">{oneIn(pc)}</dd>
        </div>
        <div>
          <dt className="text-xs text-ink-2">AI second opinion</dt>
          <dd className="tabular font-semibold">{c.ai_risk == null ? "—" : `${Math.round(c.ai_risk * 100)}% risk`}</dd>
        </div>
      </dl>
      <div className="mt-4 flex flex-wrap gap-2">
        <Link to={reportUrl(c)} className="btn btn-primary text-sm">View report</Link>
        <PreviewButton spec={specFromConj(c, rec, pc, reportUrl(c))} />
        <Link to={`/overview?sat=${c.norad_id_1}`} className="btn btn-secondary text-sm">Open the 3-D view</Link>
      </div>
    </aside>
  );
}

export default function Alerts() {
  const { data, error } = useReport48(120_000);
  const now = useNow(1000);
  const [filter, setFilter] = useState<Filter>("MANOEUVRE");
  const [open, setOpen] = useState<string | null>(null);
  const [shown, setShown] = useState(PAGE);
  const [sort, setSort] = useState<Sort>("soon");
  const rows = useMemo(() => {
    const out: Row[] = [];
    for (const b of data?.buckets ?? []) {
      if (b.recommendation === "NO-MANOEUVRE" || (filter !== "ALL" && b.recommendation !== filter)) continue;
      b.items.forEach((c, i) => out.push({ c, rec: b.recommendation, pc: b.pc_estimates[i] }));
    }
    const t = (r: Row) => Date.parse(r.c.tca_utc);
    const upcoming = out.filter((r) => t(r) > Date.now());
    return upcoming.sort(sort === "soon" ? (a, b) => t(a) - t(b) : sort === "miss" ? (a, b) => a.c.min_range_km - b.c.min_range_km : (a, b) => (b.pc ?? 0) - (a.pc ?? 0));
  }, [data, filter, sort]);
  const count = (r: Recommendation) => data?.buckets.find((b) => b.recommendation === r)?.count ?? 0;
  const sel = rows.find((r) => key(r.c) === open) ?? null;

  return (
    <div>
      <PageHeader
        title="Collision Predictions"
        subtitle={<>Close approaches in the next 48 hours that need a manoeuvre or a human check <span className="cursor-help" title={COVARIANCE_TIP}>ⓘ</span></>}
      />
      <div className="mb-4 flex flex-wrap items-center gap-3">
        <div className="segmented flex text-sm" role="group" aria-label="Filter">
          {FILTERS.map(([f, label]) => (
            <button key={f} type="button" aria-pressed={filter === f} onClick={() => { setFilter(f); setShown(PAGE); setOpen(null); }}
              className={`px-3 py-1.5 ${filter === f ? "font-medium text-ink" : "text-ink-2 hover:text-ink"}`}>
              {label} {data && <span className="tabular text-ink-2">{fmtInt(f === "ALL" ? count("MANOEUVRE") + count("REVIEW REQUIRED") : count(f))}</span>}
            </button>
          ))}
        </div>
        <label className="flex items-center gap-2 text-xs text-ink-2">
          Sort
          <select className="input py-1 text-sm" value={sort} onChange={(e) => { setSort(e.target.value as Sort); setShown(PAGE); }}>
            {SORTS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
          </select>
        </label>
        {data && <span className="text-xs text-ink-2">{fmtInt(count("NO-MANOEUVRE"))} more approaches need no manoeuvre (hidden)</span>}
      </div>
      {error && <ErrorBox error={error} />}
      <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_22rem]">
        <div>
          {!data && !error && <><p className="mb-3 text-sm text-ink-2" role="status">Screening the next 48 hours…</p><AlertCardSkeleton /></>}
          <ul className="grid gap-3 [grid-template-columns:repeat(auto-fill,minmax(17.5rem,1fr))]">
            {rows.slice(0, shown).map((r) => (
              <AlertCard key={key(r.c)} c={r.c} rec={r.rec} pc={r.pc} now={now} active={key(r.c) === open} onOpen={() => setOpen(key(r.c) === open ? null : key(r.c))} />
            ))}
          </ul>
          {rows.length > shown && (
            <button type="button" className="mt-3 text-sm underline" onClick={() => setShown((s) => s + PAGE)}>Show more ({fmtInt(rows.length - shown)} left)</button>
          )}
        </div>
        <div>{sel ? <div className="xl:sticky xl:top-4"><Detail row={sel} now={now} onClose={() => setOpen(null)} /></div> : data && <p className="panel p-5 text-sm text-ink-2 xl:sticky xl:top-4">Select an alert to see why it was flagged, its risk factors and what to do.</p>}</div>
      </div>
    </div>
  );
}
