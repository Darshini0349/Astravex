// One close approach as a compact card: risk + countdown, the two objects (each links to the Inspector),
// time in IST, miss distance and probability, then one primary action and two small secondary ones.
import { PreviewButton, specFromConj } from "./CollisionPreview";
import { Link } from "react-router";
import type { LiveConjunction, Recommendation } from "../api";
import { countdown, ist, metres, reportUrl } from "../lib/live";
import { RecommendationBadge } from "./ui";

const EDGE: Record<Recommendation, string> = { MANOEUVRE: "var(--red-alert)", "REVIEW REQUIRED": "var(--amber)", "NO-MANOEUVRE": "var(--green)" };
const oneIn = (pc: number | null | undefined) =>
  !pc ? null : pc >= 0.5 ? "1 in 2" : pc < 1e-10 ? "< 1 in 10 billion" : `1 in ${Math.round(1 / pc).toLocaleString()}`;

export function AlertCard({ c, rec, now, pc, onOpen, active = false }: {
  c: LiveConjunction;
  rec: Recommendation;
  now: number;
  pc?: number | null;
  onOpen?: () => void;
  active?: boolean;
}) {
  const left = Date.parse(c.tca_utc) - now;
  const soon = left > 0 && left < 6 * 3.6e6;
  const prob = oneIn(pc ?? c.pc_estimate);
  const stop = (e: React.MouseEvent) => e.stopPropagation();
  return (
    <li
      className={`alert-card group relative overflow-hidden rounded-[14px] border bg-[rgba(8,18,36,0.88)] px-4 py-3 backdrop-blur-md transition-colors ${
        active ? "border-[var(--blue-primary)] shadow-[0_0_0_1px_var(--blue-primary)]" : "border-[var(--panel-border)] hover:border-[rgba(56,140,255,0.55)]"} ${onOpen ? "cursor-pointer" : ""}`}
      style={{ borderLeft: `3px solid ${EDGE[rec]}` }}
      onClick={onOpen}
      onKeyDown={onOpen ? (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onOpen(); } } : undefined}
      tabIndex={onOpen ? 0 : undefined}
      aria-pressed={onOpen ? active : undefined}
    >
      <div className="flex items-center justify-between gap-2">
        <RecommendationBadge rec={rec} />
        <span className={`tabular shrink-0 whitespace-nowrap rounded-full px-2 py-0.5 text-xs font-semibold ${soon ? "bg-[rgba(255,59,92,0.14)] text-[var(--red-alert)]" : "text-ink-2"}`}>
          {left > 0 ? countdown(left) : "passed"}
        </span>
      </div>
      <p className="mt-2 flex min-w-0 items-baseline gap-1.5 text-sm font-semibold">
        <Link to={`/satellite/${c.norad_id_1}`} onClick={stop} className="truncate hover:text-[var(--cyan)] hover:underline" title={`Inspect ${c.name_1}`}>{c.name_1}</Link>
        <span className="shrink-0 text-ink-2">×</span>
        <Link to={`/satellite/${c.norad_id_2}`} onClick={stop} className="truncate hover:text-[var(--cyan)] hover:underline" title={`Inspect ${c.name_2}`}>{c.name_2}</Link>
      </p>
      <p className="tabular mt-0.5 text-xs text-ink-2">{ist(c.tca_utc)}</p>
      <dl className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-xs">
        <div><dt className="text-ink-2">Miss</dt><dd className="tabular whitespace-nowrap text-sm font-semibold text-ink">{metres(c.min_range_km)}</dd></div>
        {prob && <div><dt className="text-ink-2">Probability</dt><dd className="tabular whitespace-nowrap text-sm font-semibold text-ink">{prob}</dd></div>}
        <div><dt className="text-ink-2">Speed</dt><dd className="tabular whitespace-nowrap text-sm font-semibold text-ink">{c.relative_speed_km_s.toFixed(1)} km/s</dd></div>
      </dl>
      <div className="mt-3 flex flex-wrap items-center gap-2" onClick={stop}>
        <Link to={reportUrl(c)} className="btn btn-primary px-3 py-1 text-xs">View report</Link>
        <PreviewButton spec={specFromConj(c, rec, pc ?? null, reportUrl(c))} className="chip text-xs" />
        <Link to={`/overview?sat=${c.norad_id_1}`} className="chip text-xs">3-D view</Link>
      </div>
    </li>
  );
}

/** Placeholder cards while the next 48 h are loading. */
export function AlertCardSkeleton({ n = 6 }: { n?: number }) {
  return (
    <ul className="grid gap-3 [grid-template-columns:repeat(auto-fill,minmax(17.5rem,1fr))]" aria-hidden="true">
      {Array.from({ length: n }, (_, i) => (
        <li key={i} className="animate-pulse rounded-[14px] border border-[var(--panel-border)] bg-[rgba(8,18,36,0.7)] px-4 py-3">
          <div className="flex justify-between"><span className="h-5 w-24 rounded-full bg-white/10" /><span className="h-4 w-20 rounded bg-white/10" /></div>
          <div className="mt-3 h-4 w-4/5 rounded bg-white/10" />
          <div className="mt-2 h-3 w-1/3 rounded bg-white/10" />
          <div className="mt-3 flex gap-5"><span className="h-8 w-12 rounded bg-white/10" /><span className="h-8 w-16 rounded bg-white/10" /><span className="h-8 w-14 rounded bg-white/10" /></div>
          <div className="mt-3 flex gap-2"><span className="h-6 w-24 rounded-lg bg-white/10" /><span className="h-6 w-28 rounded-full bg-white/10" /></div>
        </li>
      ))}
    </ul>
  );
}
