// Report shown after the home scene: today's real close approaches (CelesTrak SOCRATES) sorted into manoeuvre /
// review / no manoeuvre by their collision probability, next to the ESA model's triage of the historic events.
import { useState } from "react";
import { Link } from "react-router";
import { api, RECOMMENDATIONS, type LiveConjunction, type OverviewStats, type Recommendation } from "../api";
import { fmtDate, fmtInt, fmtNum } from "../lib/format";
import { useFetch } from "../lib/useFetch";
import { ErrorBox, Loading, RecommendationBadge, STATUS } from "./ui";
import { AiReasons, AiRisk, LIVE_LIMITS, LowConfidence, Updated, WindowPicker } from "./LiveBits";

export const MANOEUVRE_PC = 1e-4; // a common operator manoeuvre threshold
export const REVIEW_PC = 1e-6; // ESA's high-risk line, the one the ESA model is trained on

export function bucketOf(p: number): Recommendation {
  return p >= MANOEUVRE_PC ? "MANOEUVRE" : p >= REVIEW_PC ? "REVIEW REQUIRED" : "NO-MANOEUVRE";
}

const oneIn = (p: number) => (p > 0 ? `1 in ${fmtInt(Math.round(1 / p))}` : "0");

export function useLiveReport(hours: number) {
  return useFetch(() => api.liveReport(50, hours), `live-report-${hours}`);
}

function Pair({ c, pc }: { c: LiveConjunction; pc: number }) {
  return (
    <li className="border-t border-[var(--border)] py-2 first:border-t-0">
      <div className="text-sm font-medium">
        <Link to={`/satellite/${c.norad_id_1}`} className="hover:underline">{c.name_1}</Link> <span className="text-ink-2">({c.norad_id_1})</span> × <Link to={`/satellite/${c.norad_id_2}`} className="hover:underline">{c.name_2}</Link> <span className="text-ink-2">({c.norad_id_2})</span>
      </div>
      <div className="tabular mt-0.5 text-xs text-ink-2">
        {fmtDate(c.tca_utc)} · miss {fmtNum(c.min_range_km, 3)} km · {fmtNum(c.relative_speed_km_s, 1)} km/s · physics Pc ≈ {oneIn(pc)}
      </div>
      <div className="mt-1 flex flex-wrap items-center gap-2">
        <AiRisk p={c.ai_risk} reasons={c.ai_reasons} />
        {c.low_confidence && <LowConfidence ages={[c.tle_age_days_1, c.tle_age_days_2]} />}
        <Link to={`/orbit?sat=${c.norad_id_1}`} className="text-xs text-[color:var(--series-1)] hover:underline">3-D view →</Link>
      </div>
      <AiReasons reasons={c.ai_reasons} />
    </li>
  );
}

function Bucket({ rec, count, items, pcs }: { rec: Recommendation; count: number; items: LiveConjunction[]; pcs: number[] }) {
  const [all, setAll] = useState(false);
  const shown = all ? items : items.slice(0, 6);
  const tip = rec === "MANOEUVRE"
    ? "Manoeuvre: physics Pc ≥ 1e-4 (1 in 10,000), i.e. a miss under about 0.46 km with the assumed covariance."
    : rec === "REVIEW REQUIRED"
      ? "Review required: physics Pc between 1e-6 and 1e-4 (miss about 0.46–0.79 km). Cautious by design: a person checks it."
      : "No manoeuvre: physics Pc below 1e-6 (1 in a million; miss over about 0.79 km).";
  const rule = rec === "MANOEUVRE" ? "Pc ≥ 1 in 10,000 (miss under ~0.46 km)" : rec === "REVIEW REQUIRED" ? "Pc 1 in a million to 1 in 10,000 (~0.46–0.79 km)" : "Pc below 1 in a million (0.79–5 km)";
  return (
    <section className="panel p-5" style={{ boxShadow: `inset 0 3px 0 ${STATUS[rec].color}` }}>
      <div className="flex items-center justify-between gap-3" title={tip}>
        <RecommendationBadge rec={rec} large />
        <span className="tabular text-2xl font-semibold">{fmtInt(count)}</span>
      </div>
      <p className="mt-1 text-xs text-ink-2">{rule}</p>
      {items.length ? (
        <ul className="mt-3">{shown.map((c, i) => <Pair key={`${c.norad_id_1}-${c.norad_id_2}-${c.tca_utc}`} c={c} pc={pcs[i]} />)}</ul>
      ) : (
        <p className="mt-3 text-sm text-ink-2">None in today's list.</p>
      )}
      {items.length > 6 && (
        <button type="button" className="mt-2 text-xs underline" onClick={() => setAll((a) => !a)}>
          {all ? "Show fewer" : `Show the ${fmtInt(items.length)} closest`}
        </button>
      )}
    </section>
  );
}

export function CollisionReport({ stats, live, hours, onHours }: { stats: OverviewStats | null; live: ReturnType<typeof useLiveReport>; hours: number; onHours: (h: number) => void }) {
  const buckets = live.data?.buckets ?? [];
  return (
    <section id="report" className="mt-6 scroll-mt-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-lg font-semibold">Live collision report</h2>
        <WindowPicker value={hours} onChange={onHours} />
      </div>
      <div className="mt-1 flex flex-wrap gap-x-4">
        <Updated what="SOCRATES close approaches" iso={live.data?.fetched_utc} />
        <Updated what="orbit elements" iso={live.data?.catalog_fetched_utc} />
      </div>
      <p className="mt-1 text-sm text-ink-2">
        <strong>Live satellites:</strong> all {fmtInt(live.data?.total ?? 0)} close approaches (within 5 km) in the next{" "}
        {hours === 168 ? "7 days" : `${hours} hours`} that CelesTrak SOCRATES has found, debris included. Each pair is sorted by a collision probability estimated
        from its miss distance with an assumed position uncertainty (σ 100 / 300 / 100 m per object, 10 m hard-body
        radius). This is a rule on public data, not this project's ML model, which needs operator CDMs.
        <span className="mt-1 block text-xs">{LIVE_LIMITS}</span>
      </p>
      {live.error && !live.data ? (
        <div className="mt-3"><ErrorBox error={live.error} onRetry={live.reload} /></div>
      ) : !live.data ? (
        <div className="mt-3"><Loading label="Loading today's close approaches…" /></div>
      ) : (
        <div className="mt-4 grid gap-4 lg:grid-cols-3">
          {buckets.map((b) => <Bucket key={b.recommendation} rec={b.recommendation} count={b.count} items={b.items} pcs={b.pc_estimates} />)}
        </div>
      )}
      {stats && (
        <div className="panel mt-4 p-5">
          <h3 className="text-sm font-semibold">Model validation on ESA history (2015–2019)</h3>
          <p className="mt-1 text-xs text-ink-2">Not live data: the main model's recommendations for ESA's anonymised 2015–2019 events, which carry no satellite names.</p>
          <div className="mt-3 flex flex-wrap gap-x-8 gap-y-2 text-sm">
            {RECOMMENDATIONS.map((r) => (
              <Link key={r} to={`/events?recommendation=${encodeURIComponent(r)}`} className="flex items-center gap-2 hover:underline">
                <RecommendationBadge rec={r} />
                <span className="tabular font-medium">{fmtInt(stats.recommendation_counts[r])}</span>
              </Link>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
