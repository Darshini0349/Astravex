// One collision report: /reports/<id1>-<id2>-<tca unix seconds>, from the shared 48 h report.
import { PreviewButton, specFromConj } from "../components/CollisionPreview";
import { useEffect, useState } from "react";
import { Link, useParams } from "react-router";
import { ErrorBox, Loading, RecommendationBadge } from "../components/ui";
import { insp, KIND_LABEL, oneIn, owner, type Details } from "../lib/inspector";
import { COVARIANCE_TIP, countdown, ist, metres, pairId, plainReasons, useNow, useReport48, utcFull } from "../lib/live";
import { reportRows, WindowBadge, windowOf } from "./Reports";

function Obj({ id, name, d }: { id: number; name: string; d: Details | null | undefined }) {
  return (
    <div className="rounded-lg border border-white/10 p-4">
      <p className="font-semibold"><Link to={`/satellite/${id}`} className="hover:underline">{name}</Link></p>
      <dl className="mt-2 grid grid-cols-2 gap-2 text-sm">
        <div><dt className="text-xs text-ink-2">NORAD ID</dt><dd className="tabular">{id}</dd></div>
        <div><dt className="text-xs text-ink-2">Type</dt><dd>{d === undefined ? "…" : d?.kind ? KIND_LABEL[d.kind] : d?.object_type ?? "Unknown"}</dd></div>
        <div className="col-span-2"><dt className="text-xs text-ink-2">Owner</dt><dd>{d === undefined ? "…" : owner(d?.owner)}</dd></div>
      </dl>
    </div>
  );
}

export default function CollisionReportPage() {
  const { pair } = useParams();
  const { data, error } = useReport48(60_000);
  const now = useNow(1000);
  const [generated] = useState(() => Date.now());
  const row = reportRows(data).find((r) => pairId(r.c) === pair);
  const [d1, setD1] = useState<Details | null | undefined>(undefined);
  const [d2, setD2] = useState<Details | null | undefined>(undefined);
  useEffect(() => {
    if (!row) return;
    insp.details(row.c.norad_id_1).then(setD1, () => setD1(null));
    insp.details(row.c.norad_id_2).then(setD2, () => setD2(null));
  }, [row?.c.norad_id_1, row?.c.norad_id_2]); // eslint-disable-line react-hooks/exhaustive-deps

  const back = <Link to="/reports" className="no-print text-sm text-[color:var(--series-1)] hover:underline">← All collision reports</Link>;
  if (error) return <div className="space-y-4">{back}<ErrorBox error={error} /></div>;
  if (!data) return <Loading label="Loading the report…" />;
  if (!row) {
    return (
      <div className="space-y-4">{back}
        <p className="panel p-5 text-sm">This approach is no longer in the next-48 h Manoeuvre/Review list (it may have passed or been re-screened).</p>
      </div>
    );
  }
  const { c, rec, pc } = row;
  const tca = Date.parse(c.tca_utc);
  const why = plainReasons(c.ai_reasons);
  const updated = data.catalog_fetched_utc ?? data.fetched_utc;
  return (
    <article className="report space-y-5">
      {back}
      <section className="panel p-6">
        <WindowBadge w={windowOf(tca, now)} large />
        <p className="tabular mt-3 text-3xl font-bold">{tca > now ? `Closest approach in ${countdown(tca - now).replace(/^in /, "")}` : "Closest approach has passed"}</p>
        <p className="mt-2 text-lg">Time of closest approach: <b>{ist(tca)}</b> <span className="text-ink-2">({utcFull(tca)})</span></p>
        <p className="mt-1 text-sm text-ink-2">Prediction window: {ist(now)} → {ist(now + 48 * 3.6e6)}</p>
        <p className="text-sm text-ink-2">Report generated: {ist(generated)} · Data updated: {ist(updated)}</p>
      </section>

      <section className="panel p-6">
        <p className="text-lg leading-relaxed">
          <b>{c.name_1}</b> and <b>{c.name_2}</b> are predicted to pass <b>{metres(c.min_range_km)}</b> apart on <b>{ist(tca)}</b>. Recommendation: <RecommendationBadge rec={rec} />
        </p>
      </section>

      <div className="grid gap-4 md:grid-cols-2">
        <Obj id={c.norad_id_1} name={c.name_1} d={d1} />
        <Obj id={c.norad_id_2} name={c.name_2} d={d2} />
      </div>

      <div className="grid gap-4 md:grid-cols-2">
        <section className="panel p-5">
          <h2 className="font-semibold">Risk</h2>
          <dl className="mt-2 grid grid-cols-2 gap-3">
            <div><dt className="text-xs text-ink-2">Collision probability <span className="cursor-help" title={COVARIANCE_TIP}>ⓘ</span></dt><dd className="tabular text-xl font-bold">{oneIn(pc)}</dd></div>
            <div><dt className="text-xs text-ink-2">AI risk (second opinion)</dt><dd className="tabular text-xl font-bold">{c.ai_risk != null ? `${Math.round(c.ai_risk * 100)}%` : "—"}</dd></div>
          </dl>
        </section>
        <section className="panel p-5">
          <h2 className="font-semibold">Encounter</h2>
          <dl className="mt-2 grid grid-cols-2 gap-3">
            <div><dt className="text-xs text-ink-2">Miss distance</dt><dd className="tabular text-xl font-bold">{metres(c.min_range_km)}</dd></div>
            <div><dt className="text-xs text-ink-2">Relative speed</dt><dd className="tabular text-xl font-bold">{c.relative_speed_km_s.toFixed(1)} km/s</dd></div>
          </dl>
        </section>
      </div>

      {why.length > 0 && (
        <section className="panel p-5">
          <h2 className="font-semibold">Why</h2>
          <ul className="mt-1 list-disc pl-5">{why.map((w) => <li key={w}>{w}</li>)}</ul>
        </section>
      )}

      <section className="panel p-5">
        <h2 className="font-semibold">Recommended action</h2>
        <p className="mt-1 text-lg">{tca - 3 * 3.6e6 > now
          ? <>Decide before <b>{ist(tca - 3 * 3.6e6)}</b>.</>
          : <>The 3-hour decision deadline ({ist(tca - 3 * 3.6e6)}) has passed: <b>decide now</b>.</>}</p>
      </section>

      <div className="no-print flex flex-wrap gap-2">
        <Link to={`/overview?sat=${c.norad_id_1}`} className="btn btn-secondary text-sm">Open 3-D view</Link>
        <PreviewButton spec={specFromConj(c, rec, pc)} />
        <button type="button" className="btn btn-primary text-sm" onClick={() => window.print()}>Print / Save as PDF</button>
      </div>
    </article>
  );
}
