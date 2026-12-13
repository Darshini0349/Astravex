import { lazy, Suspense, useState } from "react";
import { Link } from "react-router";
import { CollisionReport, useLiveReport } from "../components/CollisionReport";
import { api, RECOMMENDATIONS, type OverviewStats, type Recommendation } from "../api";
import { DataTable } from "../components/DataTable";
import { Plot } from "../components/Plot";
import { TryPrediction } from "../components/TryPrediction";
import { ChartCard, ErrorBox, LegendKey, Loading, PageHeader, RecommendationBadge, SegmentedBar, STATUS, StatTile } from "../components/ui";
import { fmtInt, fmtNum, fmtPct } from "../lib/format";
import { cssVar } from "../lib/theme";
import { useFetch } from "../lib/useFetch";

const POOL_LABELS: Record<string, string> = {
  "S2 r0": "Grouped 5-fold CV (all events)",
  "S1 official": "Official ESA test split",
  "S4 all years": "Chronological (2016–2018)",
};

function PredictedHistogram({ s }: { s: OverviewStats }) {
  const { edges, counts } = s.predicted_histogram;
  const mids = edges.slice(0, -1).map((e, i) => (e + edges[i + 1]) / 2);
  // the lowest bin holds the many negligible-risk events at the -10 clip: drawn, it would flatten everything else
  const lowest = RECOMMENDATIONS.reduce((a, r) => a + (counts[r][0] ?? 0), 0);
  const data = () =>
    RECOMMENDATIONS.map((r) => ({
      type: "bar", name: STATUS[r].label, x: mids.slice(1), y: counts[r].slice(1), width: 0.42,
      marker: { color: cssVar(r === "MANOEUVRE" ? "--status-critical" : r === "REVIEW REQUIRED" ? "--status-warning" : "--status-good"), line: { color: cssVar("--surface"), width: 1 }, cornerradius: 3 },
      hovertemplate: `%{y:,} events<br>forecast %{x:.2f} ± 0.25<extra>${STATUS[r].label}</extra>`,
    }));
  const layout = () => ({
    barmode: "stack",
    xaxis: { title: { text: "Forecast final log10 Pc (median)" }, range: [edges[1] - 0.3, 0.3] },
    yaxis: { title: { text: "Events" }, rangemode: "tozero" },
    shapes: [{ type: "line", x0: -6, x1: -6, yref: "paper", y0: 0, y1: 1, line: { color: cssVar("--status-critical"), width: 1, dash: "dash" } }],
    annotations: [{ x: -6, y: 1, yref: "paper", text: "high-risk threshold", showarrow: false, xanchor: "left", yanchor: "top", font: { size: 11, color: cssVar("--ink-2") } }],
  });
  return (
    <ChartCard
      title="Forecast final risk by recommendation"
      subtitle={`Median forecast of the final CDM's log10 Pc for every scored event. Not drawn: the ${fmtInt(lowest)} events forecast below ${fmtNum(edges[1], 1)} (mostly at the −10 clip, negligible risk); the table lists every bin.`}
      legend={RECOMMENDATIONS.map((r) => <LegendKey key={r} color={STATUS[r].color} label={STATUS[r].label} />)}
      chart={<Plot data={data} layout={layout} height={300} ariaLabel="Stacked histogram of forecast final log10 Pc by recommendation" />}
      table={
        <DataTable
          rows={mids.map((m, i) => ({ m, i }))}
          rowKey={(r) => r.i}
          columns={[
            { key: "bin", header: "Forecast log10 Pc", cell: (r) => `${fmtNum(edges[r.i], 1)} to ${fmtNum(edges[r.i + 1], 1)}` },
            ...RECOMMENDATIONS.map((rec) => ({ key: rec, header: STATUS[rec].label, numeric: true, cell: (r: { i: number }) => fmtInt(counts[rec][r.i]) })),
          ]}
        />
      }
    />
  );
}

function OutcomeTable({ s }: { s: OverviewStats }) {
  const get = (r: Recommendation, h: boolean) => s.outcome.find((o) => o.recommendation === r && o.high_risk === h)?.count ?? 0;
  const totalHr = RECOMMENDATIONS.reduce((a, r) => a + get(r, true), 0);
  if (!s.outcome.length) return null;
  return (
    <section className="panel p-5 sm:p-6">
      <h2 className="text-base font-semibold">Held-out triage against the actual outcome</h2>
      <p className="mt-0.5 text-sm text-ink-2">
        Out-of-fold recommendations for the {fmtInt(s.scoring_modes.out_of_fold ?? 0)} labelled ESA events, each scored by a model that never saw it.
      </p>
      <table className="mt-4 w-full text-sm">
        <thead>
          <tr className="border-b border-line text-left text-xs text-ink-2">
            <th className="py-2 font-medium">Recommendation</th>
            <th className="py-2 pl-4 text-right font-medium">Actually high risk</th>
            <th className="py-2 pl-4 text-right font-medium">Not high risk</th>
            <th className="py-2 pl-4 text-right font-medium">Share of high-risk events</th>
          </tr>
        </thead>
        <tbody className="tabular">
          {RECOMMENDATIONS.map((r) => (
            <tr key={r} className="border-b border-line last:border-0">
              <td className="py-2"><RecommendationBadge rec={r} /></td>
              <td className="py-2 pl-4 text-right">{fmtInt(get(r, true))}</td>
              <td className="py-2 pl-4 text-right">{fmtInt(get(r, false))}</td>
              <td className="py-2 pl-4 text-right">{fmtPct(totalHr ? get(r, true) / totalHr : null)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-3 text-xs text-ink-2">
        High-risk events recommended “No manoeuvre” are the dangerous misses; the review queue trades analyst time for fewer of them.
      </p>
    </section>
  );
}

function HeldOutTable({ s }: { s: OverviewStats }) {
  const pools = Object.entries(s.held_out);
  if (!pools.length) return null;
  const metrics: [string, string, (v: number | undefined) => string][] = [
    ["n_events", "Events", (v) => fmtInt(v)],
    ["clf_f2", "F2 (alarm)", (v) => fmtNum(v, 3)],
    ["lrp_f2", "F2 of latest-risk rule", (v) => fmtNum(v, 3)],
    ["clf_pr_auc", "PR-AUC", (v) => fmtNum(v, 3)],
    ["coverage", "Interval coverage", (v) => fmtPct(v)],
    ["coverage_high_risk", "Coverage, high-risk events", (v) => fmtPct(v)],
    ["review_rate", "Review rate", (v) => fmtPct(v)],
    ["missed_high_risk", "Missed high-risk events", (v) => fmtInt(v)],
  ];
  return (
    <section className="panel p-5 sm:p-6">
      <h2 className="text-base font-semibold">How the deployed configuration performed on unseen data</h2>
      <p className="mt-0.5 text-sm text-ink-2">From the Phase 5 evaluation stored with model {s.model_version}. Nominal interval coverage is 90%.</p>
      <div className="mt-4 overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-line text-left text-xs text-ink-2">
              <th className="py-2 pr-4 font-medium">Metric</th>
              {pools.map(([p]) => (
                <th key={p} className="py-2 pl-4 text-right font-medium">{POOL_LABELS[p] ?? p}</th>
              ))}
            </tr>
          </thead>
          <tbody className="tabular">
            {metrics.map(([k, label, f]) => (
              <tr key={k} className="border-b border-line last:border-0">
                <td className="py-2 pr-4 text-ink-2">{label}</td>
                {pools.map(([p, m]) => (
                  <td key={p} className="py-2 pl-4 text-right">{f(m[k])}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

const CinematicIntro = lazy(() => import("../components/CinematicIntro"));

function Hero({ live, hours }: { live: ReturnType<typeof useLiveReport>; hours: number }) {
  const [done, setDone] = useState(false);
  return (
    <div className="relative mb-6">
      <Suspense fallback={<div className="panel h-[560px] sm:h-[680px]"><Loading label="Loading the 3-D scene…" /></div>}>
        <CinematicIntro onDone={() => setDone(true)} />
      </Suspense>
      {done && (
        <div className="report-pop absolute bottom-10 right-5 w-72 rounded-xl border border-white/15 bg-[#060b18]/80 p-4 text-white backdrop-blur">
          <p className="text-xs uppercase tracking-[0.18em] text-[#9fc3ff]">{hours === 168 ? "Next 7 days" : `Next ${hours} h`} · close approaches</p>
          {live.data ? (
            <ul className="mt-2 space-y-1 text-sm">
              {RECOMMENDATIONS.map((r) => (
                <li key={r} className="flex items-center justify-between gap-3">
                  <span className="flex items-center gap-2"><span className="inline-block size-2.5 rounded-full" style={{ background: STATUS[r].color }} />{STATUS[r].label}</span>
                  <span className="tabular font-semibold">{fmtInt(live.data?.buckets.find((b) => b.recommendation === r)?.count ?? 0)}</span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="mt-2 text-sm text-[#c5d3ef]">{live.error ? "Live data unavailable" : "Loading…"}</p>
          )}
          <div className="mt-3 flex gap-2">
            <a href="#report" className="btn btn-primary text-xs">Full report</a>
          </div>
        </div>
      )}
    </div>
  );
}

export default function Overview() {
  const [hours, setHours] = useState(48);
  const live = useLiveReport(hours);
  const { data: s, error, loading, reload } = useFetch(api.overview, "overview");
  if (error && !s) return <ErrorBox error={error} onRetry={reload} />;
  if (!s) return <Loading />;
  const rc = s.recommendation_counts;
  return (
    <div className={loading ? "opacity-60 transition-opacity" : "transition-opacity"}>
      <PageHeader
        title="Overview"
        subtitle="Collision-risk triage of ESA Kelvins conjunction events: each event is forecast from the CDMs available two days before closest approach."
      />
      <Hero live={live} hours={hours} />
      <CollisionReport stats={s} live={live} hours={hours} onHours={setHours} />
      <h2 className="mt-10 text-lg font-semibold">Model validation on ESA history (2015–2019)</h2>
      <p className="mt-1 mb-4 text-sm text-ink-2">Not live data: how the main model performs on ESA's real, anonymised conjunction events, each forecast only from the CDMs issued at least 2 days before closest approach.</p>
      <div className="mt-8" />
      {s.n_events === 0 && (
        <div className="mb-6">
          <ErrorBox error="The database is empty. Load and score the ESA events with `python -m backend.app.cli bootstrap`." />
        </div>
      )}
      <div className="mb-6">
        <TryPrediction />
      </div>
      <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
        <StatTile label="Conjunction events" value={fmtInt(s.n_events)} detail={`${fmtInt(s.n_scored)} scored`} />
        <StatTile label="Labelled events" value={fmtInt(s.n_eligible)} detail="valid final CDM within 1 day of TCA" />
        <StatTile label="Actually high risk" value={fmtInt(s.n_high_risk)} detail="final log10 Pc ≥ −6" />
        <StatTile
          label="Awaiting review"
          tip="Cautious by design: whenever the forecast is not clear-cut (the 90% interval crosses the 1-in-a-million line, the classifier alarm fires or the event looks unusual), the event goes to a human instead of being dismissed."
          value={fmtInt(s.review_queue)}
          detail={<Link to="/events?recommendation=REVIEW%20REQUIRED&reviewed=false" className="underline">Open the queue</Link>}
        />
      </div>

      <section className="mt-6 panel p-5 sm:p-6">
        <h2 className="text-base font-semibold">Current recommendations</h2>
        <div className="mt-3">
          <SegmentedBar
            ariaLabel={RECOMMENDATIONS.map((r) => `${STATUS[r].label}: ${rc[r]}`).join(", ")}
            parts={RECOMMENDATIONS.map((r) => ({ label: STATUS[r].label, value: rc[r], color: STATUS[r].color, ink: r === "REVIEW REQUIRED" ? "#0b0b0b" : "#ffffff" }))}
          />
        </div>
        <div className="mt-3 flex flex-wrap gap-x-6 gap-y-2 text-sm">
          {RECOMMENDATIONS.map((r) => (
            <Link key={r} to={`/events?recommendation=${encodeURIComponent(r)}`} className="flex items-center gap-2 hover:underline">
              <RecommendationBadge rec={r} />
              <span className="tabular font-medium">{fmtInt(rc[r])}</span>
            </Link>
          ))}
        </div>
        {rc.MANOEUVRE === 0 && (
          <p className="mt-3 text-xs text-ink-2">
            No event reaches “Manoeuvre”: final risks are bimodal, so a 90% interval rarely lies entirely above −6. The
            policy therefore acts as triage: confident dismissals plus a review queue.
          </p>
        )}
      </section>

      <div className="mt-6 grid gap-6 lg:grid-cols-2">
        <PredictedHistogram s={s} />
        <OutcomeTable s={s} />
      </div>
      <div className="mt-6">
        <HeldOutTable s={s} />
      </div>
    </div>
  );
}
