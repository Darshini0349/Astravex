// Live (home): what is happening now, in one screen.
import { lazy, Suspense, useCallback, useMemo, useState } from "react";
import { Link, useNavigate } from "react-router";
import type { LiveSatellites } from "../api";
import { AlertCard } from "../components/AlertCard";
import { ErrorBoundary } from "../components/ErrorBoundary";
import { Card, ErrorBox, Loading, Notice, PageHeader, StatTile } from "../components/ui";
import { fmtInt } from "../lib/format";
import { useNow, useReport48 } from "../lib/live";

const LiveSky = lazy(() => import("../components/LiveSky"));

const ago = (iso: string | null | undefined, now: number) => {
  if (!iso) return "—";
  const min = Math.max(0, Math.round((now - Date.parse(iso)) / 60_000));
  return min < 60 ? `${min} min ago` : `${Math.floor(min / 60)} h ${min % 60} min ago`;
};

export default function Live() {
  const { data, error } = useReport48(120_000);
  const [cat, setCat] = useState<{ count: number; fetched: string } | null>(null);
  const now = useNow(1000);
  const navigate = useNavigate();
  const onCatalogue = useCallback((c: LiveSatellites) => setCat({ count: c.count, fetched: c.fetched_utc }), []);
  const man = data?.buckets.find((b) => b.recommendation === "MANOEUVRE");
  const red = useMemo(() => [...new Set((man?.items ?? []).flatMap((c) => [c.norad_id_1, c.norad_id_2]))], [man]);
  const updated = cat?.fetched ?? data?.catalog_fetched_utc ?? null;
  const screenPair = useCallback(async (a: number, b: number, tca: string) => {
    navigate(`/orbit?pair=${a},${b},${encodeURIComponent(tca)}`);
  }, [navigate]);

  return (
    <div>
      <PageHeader
        title="Live"
        subtitle={`ASTRAVEX watches ${cat ? fmtInt(cat.count) : "30,994"} objects in orbit and warns operators about dangerous close approaches in the next 48 hours.`}
      />
      <div className="mb-6 grid grid-cols-2 gap-4 lg:grid-cols-4">
        <StatTile label="Objects tracked" value={cat ? fmtInt(cat.count) : "…"} />
        <StatTile label="Close approaches (48 h)" value={data ? fmtInt(data.total) : "…"} detail="within 5 km" />
        <StatTile label="Manoeuvre alerts" value={<span style={{ color: "var(--status-critical)" }}>{man ? fmtInt(man.count) : "…"}</span>} detail="next 48 h" />
        <StatTile label="Last updated" value={<span className="text-xl">{ago(updated, now)}</span>} detail={updated ? new Date(updated).toISOString().slice(11, 16) + " UTC" : undefined} />
      </div>

      <ErrorBoundary fallback={(e) => <Notice tone="warning" title="3-D globe unavailable">{e.message}</Notice>}>
        <Suspense fallback={<Card className="mb-6"><Loading label="Loading the live globe…" /></Card>}>
          <LiveSky simple highlight={red} onCatalogue={onCatalogue} onScreenPair={screenPair} />
        </Suspense>
      </ErrorBoundary>

      <section aria-label="Top alerts">
        <div className="mb-3 flex items-baseline justify-between gap-3">
          <h2 className="text-lg font-semibold">Top 5 alerts</h2>
          <Link to="/alerts" className="text-sm font-medium text-[color:var(--series-1)] hover:underline">All alerts →</Link>
        </div>
        {error && <ErrorBox error={error} />}
        {!data && !error && <Loading />}
        {man && man.items.length === 0 && <p className="text-sm text-ink-2">No Manoeuvre-level approach in the next 48 hours.</p>}
        <ul className="grid gap-3 md:grid-cols-2 xl:grid-cols-5">
          {man?.items.slice(0, 5).map((c) => <AlertCard key={`${c.norad_id_1}-${c.norad_id_2}-${c.tca_utc}`} c={c} rec="MANOEUVRE" now={now} />)}
        </ul>
      </section>
    </div>
  );
}
