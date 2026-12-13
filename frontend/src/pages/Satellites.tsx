// Satellite Inspector landing view: search, quick picks, watch list, most at risk, recently viewed.
import { useEffect, useState } from "react";
import { Link } from "react-router";
import { LevelBadge } from "../components/LevelBadge";
import { SatSearch } from "../components/SatSearch";
import { ErrorBox, Loading, PageHeader } from "../components/ui";
import { countdown, timeUtc, useNow } from "../lib/live";
import { insp, KIND_ICON, oneIn, recent, type AtRisk, type SearchItem, type WatchItem } from "../lib/inspector";

const QUICK = [
  { id: 25544, label: "ISS" },
  { id: 48274, label: "Tiangong" },
  { id: 20580, label: "Hubble" },
];

export default function Satellites() {
  const now = useNow(1000);
  const [watch, setWatch] = useState<WatchItem[] | null>(null);
  const [risky, setRisky] = useState<AtRisk[] | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [isro, setIsro] = useState<SearchItem[] | null>(null);
  const [isroOpen, setIsroOpen] = useState(false);
  const rec = recent();

  useEffect(() => {
    insp.watchlist().then((r) => setWatch(r.items)).catch(() => setWatch([]));
    insp.atRisk(10).then((r) => setRisky(r.items)).catch((e) => setErr(String(e.message ?? e)));
  }, []);

  const openIsro = () => {
    setIsroOpen((o) => !o);
    if (!isro) insp.search("", "IND", 200).then((r) => setIsro(r.items)).catch(() => setIsro([]));
  };

  return (
    <div className="space-y-6">
      <PageHeader title="Satellite Inspector" subtitle="Pick any satellite to see its collision risk and nearest objects." />
      <section className="panel p-5">
        <SatSearch large autoFocus />
        <div className="mt-3 flex flex-wrap gap-2">
          {QUICK.map((q) => (
            <Link key={q.id} to={`/satellite/${q.id}`} className="chip">{q.label} <span className="text-ink-2">({q.id})</span></Link>
          ))}
          <button type="button" className={`chip ${isroOpen ? "chip-on" : ""}`} onClick={openIsro} aria-expanded={isroOpen}>ISRO satellites ▾</button>
        </div>
        {isroOpen && (
          <div className="mt-3 max-h-64 overflow-auto">
            {!isro ? <Loading label="Loading ISRO satellites…" /> : isro.length === 0 ? <p className="text-sm text-ink-2">No objects with owner IND found.</p> : (
              <ul className="grid gap-1 sm:grid-cols-2 lg:grid-cols-3">
                {isro.map((s) => (
                  <li key={s.norad_id}>
                    <Link to={`/satellite/${s.norad_id}`} className="flex gap-2 rounded px-2 py-1 text-sm hover:bg-white/5">
                      <span aria-hidden="true">{KIND_ICON[s.kind ?? "unknown"]}</span><span className="truncate">{s.name}</span>
                      <span className="tabular ml-auto text-xs text-ink-2">{s.norad_id} · {s.regime}</span>
                    </Link>
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}
      </section>

      <div className="grid gap-6 lg:grid-cols-2">
        <section className="panel p-5">
          <h2 className="text-base font-semibold">Watch list</h2>
          {!watch ? <Loading /> : watch.length === 0 ? (
            <p className="mt-2 text-sm text-ink-2">Open a satellite and press “Watch this satellite” to add it here.</p>
          ) : (
            <ul className="mt-2 divide-y divide-white/5">
              {watch.map((w) => (
                <li key={w.norad_id}>
                  <Link to={`/satellite/${w.norad_id}`} className="flex items-center gap-3 py-2 text-sm hover:text-white">
                    <LevelBadge level={w.status} />
                    <span className="truncate">{w.name}</span>
                    <span className="tabular ml-auto text-xs text-ink-2">{w.next_tca_utc ? `next ${countdown(Date.parse(w.next_tca_utc) - now)}` : "no approach < 5 km"}</span>
                  </Link>
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className="panel p-5">
          <h2 className="text-base font-semibold">Most at risk now</h2>
          {err ? <ErrorBox error={err} /> : !risky ? <Loading /> : (
            <ol className="mt-2 divide-y divide-white/5">
              {risky.map((r, i) => (
                <li key={r.norad_id}>
                  <Link to={`/satellite/${r.norad_id}`} className="flex items-center gap-3 py-2 text-sm hover:text-white">
                    <span className="tabular w-5 text-ink-2">{i + 1}</span>
                    <LevelBadge level={r.recommendation} />
                    <span className="truncate">{r.name}</span>
                    <span className="tabular ml-auto shrink-0 text-xs text-ink-2" title={`with ${r.other} · ${timeUtc(r.tca_utc)}`}>{oneIn(r.pc)}</span>
                  </Link>
                </li>
              ))}
            </ol>
          )}
        </section>
      </div>

      {rec.length > 0 && (
        <section className="panel p-5">
          <h2 className="text-base font-semibold">Recently viewed</h2>
          <div className="mt-2 flex flex-wrap gap-2">
            {rec.map((r) => <Link key={r.norad_id} to={`/satellite/${r.norad_id}`} className="chip">{r.name} <span className="text-ink-2">({r.norad_id})</span></Link>)}
          </div>
        </section>
      )}
    </div>
  );
}
