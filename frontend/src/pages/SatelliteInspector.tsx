// Satellite Inspector: /satellite/<NORAD_ID>. One satellite's 48 h collision risk against every tracked object.
import { PreviewButton } from "../components/CollisionPreview";
import { lazy, Suspense, useEffect, useMemo, useState } from "react";
import { Link, useParams } from "react-router";
import { apiKey, ApiError } from "../api";
import { LevelBadge } from "../components/LevelBadge";
import { Plot } from "../components/Plot";
import { SatSearch } from "../components/SatSearch";
import { ErrorBox, Loading } from "../components/ui";
import { COVARIANCE_TIP, countdown, metres, plainReasons, timeUtc, useNow } from "../lib/live";
import { cssVar } from "../lib/theme";
import {
  insp, KIND_ICON, KIND_LABEL, LEVEL, oneIn, owner, pcBar, pushRecent,
  type Approach, type Details, type Kind, type Nearest, type Risk, type Timeline,
} from "../lib/inspector";

const FocusView = lazy(() => import("../components/FocusView").then((m) => ({ default: m.FocusView })));

const TYPE_LABEL: Record<string, string> = { Payload: "Payload", "Rocket body": "Rocket body", Debris: "Debris" };
const kindGroup = (k: Kind) => (k === "rocket" ? "rocket" : k === "debris" ? "debris" : k === "unknown" || !k ? "other" : "satellite");
const SERIES = ["#ff4d5e", "#ffb547", "#4cc3ff", "#b48cff", "#5be3a1", "#ffffff"];

function Info({ tip }: { tip: string }) {
  return <span className="cursor-help text-ink-2" title={tip} aria-label={tip}>ⓘ</span>;
}

function Fact({ k, v }: { k: string; v: React.ReactNode }) {
  return (
    <div>
      <dt className="text-xs text-ink-2">{k}</dt>
      <dd className="tabular text-sm font-medium">{v}</dd>
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ header card

function HeaderCard({ d }: { d: Details }) {
  const o = d.orbit;
  return (
    <section className="panel p-5">
      <div className="flex flex-wrap items-center gap-3">
        <span className="text-2xl" aria-hidden="true">{KIND_ICON[d.kind ?? "unknown"]}</span>
        <h2 className="text-lg font-semibold">{d.name}</h2>
        <span className="tabular text-sm text-ink-2">NORAD {d.norad_id}{d.intl_designator ? ` · ${d.intl_designator}` : ""}</span>
        {d.low_confidence && <span className="rounded-full border border-[color:var(--status-warning)] px-2 py-0.5 text-[11px] font-semibold text-[color:var(--status-warning)]" title="Elements older than 7 days: SGP4 errors of 10+ km">LOW CONFIDENCE</span>}
      </div>
      <dl className="mt-4 grid grid-cols-2 gap-x-6 gap-y-3 sm:grid-cols-4 lg:grid-cols-6">
        <Fact k="Owner" v={owner(d.owner)} />
        <Fact k="Type" v={d.kind ? KIND_LABEL[d.kind] : (TYPE_LABEL[d.object_type ?? ""] ?? d.object_type ?? "Unknown")} />
        <Fact k="Launched" v={d.launch_date ?? "—"} />
        <Fact k="Years in orbit" v={d.years_in_orbit !== null ? d.years_in_orbit.toFixed(1) : "—"} />
        <Fact k="Regime" v={o.regime} />
        <Fact k="Altitude" v={`${Math.round(o.perigee_km).toLocaleString()}–${Math.round(o.apogee_km).toLocaleString()} km`} />
        <Fact k="Inclination" v={`${o.inclination_deg.toFixed(1)}°`} />
        <Fact k="Period" v={`${o.period_min.toFixed(1)} min`} />
        <Fact k="Speed now" v={`${d.state.speed_km_s.toFixed(2)} km/s`} />
        <Fact k="Now" v={d.state.sunlit ? "☀ In sunlight" : "● In shadow"} />
        <Fact k="TLE age" v={`${d.tle_age_days.toFixed(1)} days`} />
        <Fact k="Status" v={d.ops_status ?? "—"} />
      </dl>
    </section>
  );
}

// ------------------------------------------------------------------------------------------------ risk summary

function RiskSummary({ r, now }: { r: Risk; now: number }) {
  const w = r.worst;
  const l = LEVEL[r.status];
  return (
    <section className="panel p-5" style={{ boxShadow: `inset 0 0 0 1px color-mix(in srgb, ${l.color} 40%, transparent)` }}>
      <div className="flex flex-wrap items-center gap-4">
        <LevelBadge level={r.status} large />
        <p className="text-sm text-ink-2">48 h status, from the worst close approach.</p>
      </div>
      {r.n_close === 0 ? (
        <p className="mt-4 rounded-lg bg-[color:color-mix(in_srgb,var(--status-good)_14%,transparent)] p-4 text-base font-semibold text-[color:var(--status-good)]">
          ✓ No close approaches within 5 km in the next 48 h
        </p>
      ) : (
        <div className="mt-4 grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <p className="text-xs text-ink-2">Highest collision probability <Info tip={COVARIANCE_TIP} /></p>
            <p className="tabular text-2xl font-bold" style={{ color: l.color }}>{oneIn(r.max_pc)}</p>
            <div className="mt-1 h-2 rounded-full bg-white/10" aria-hidden="true">
              <div className="h-2 rounded-full" style={{ width: `${pcBar(r.max_pc) * 100}%`, background: "linear-gradient(90deg, var(--status-good), var(--status-warning), var(--status-critical))" }} />
            </div>
          </div>
          <div>
            <p className="text-xs text-ink-2">Close approaches (&lt; 5 km)</p>
            <p className="tabular text-2xl font-bold">{r.n_close}</p>
            <p className="text-xs text-ink-2">closest {r.closest_km !== null ? metres(r.closest_km) : "—"}</p>
          </div>
          <div>
            <p className="text-xs text-ink-2">Most dangerous approach in</p>
            <p className="tabular text-2xl font-bold">{w ? countdown(Date.parse(w.tca_utc) - now) : "—"}</p>
            <p className="truncate text-xs text-ink-2">{w ? `with ${w.name}` : ""}</p>
          </div>
          <div>
            <p className="text-xs text-ink-2">AI risk (second opinion) <Info tip="Bridge model trained on ESA data, scoring the live approach; physics Pc decides the status." /></p>
            <p className="tabular text-2xl font-bold">{w?.ai_risk != null ? `${Math.round(w.ai_risk * 100)}%` : "—"}</p>
          </div>
        </div>
      )}
    </section>
  );
}

// ------------------------------------------------------------------------------------------------ close approaches

function PairDetail({ a, tl, now, me }: { a: Approach; tl: Timeline | null; now: number; me: { id: number; name: string } }) {
  const s = tl?.series.find((x) => x.norad_id === a.norad_id);
  const why = plainReasons(a.ai_reasons);
  return (
    <div className="grid gap-4 border-t border-white/10 bg-white/[0.02] p-4 lg:grid-cols-[1fr_2fr]">
      <div className="space-y-3 text-sm">
        <h4 className="font-semibold">{a.name} <span className="text-ink-2">({a.norad_id})</span></h4>
        <p className="tabular text-ink-2">{timeUtc(a.tca_utc)} · in {countdown(Date.parse(a.tca_utc) - now)}</p>
        {a.miss_rtn_km && (
          <dl className="grid grid-cols-3 gap-2">
            <Fact k="Radial" v={metres(Math.abs(a.miss_rtn_km[0]))} />
            <Fact k="In-track" v={metres(Math.abs(a.miss_rtn_km[1]))} />
            <Fact k="Cross-track" v={metres(Math.abs(a.miss_rtn_km[2]))} />
          </dl>
        )}
        {why.length > 0 && (
          <div>
            <p className="font-semibold">Why</p>
            <ul className="list-disc pl-5">{why.map((x) => <li key={x}>{x}</li>)}</ul>
          </div>
        )}
        <PreviewButton spec={{ id1: me.id, name1: me.name, id2: a.norad_id, name2: a.name, tca: a.tca_utc, missKm: a.miss_distance_km, speedKmS: a.relative_speed_km_s, pc: a.pc, rec: a.recommendation }} />
        <p className="text-xs text-ink-2">The 3-D view below jumps to this closest approach.</p>
      </div>
      <div>
        {!s ? <Loading label="Loading separation…" /> : (
          <Plot
            height={220}
            ariaLabel={`Separation from ${a.name} over the next 48 hours`}
            data={() => [{
              type: "scatter", mode: "lines", x: s.distance_km.map((_, i) => (i * tl!.step_min) / 60), y: s.distance_km,
              line: { color: cssVar("--series-1"), width: 2 }, hovertemplate: "+%{x:.1f} h: %{y:.1f} km<extra></extra>",
            }, {
              type: "scatter", mode: "markers", x: [(Date.parse(a.tca_utc) - Date.parse(tl!.start_utc)) / 3.6e6], y: [Math.max(a.miss_distance_km, 1e-3)],
              marker: { size: 10, color: "#ff4d5e" }, hovertemplate: `closest: ${metres(a.miss_distance_km)}<extra></extra>`,
            }]}
            layout={() => ({ showlegend: false, xaxis: { title: { text: "Hours from now" } }, yaxis: { title: { text: "km (log)" }, type: "log" }, margin: { l: 52, r: 10, t: 8, b: 40 } })}
          />
        )}
      </div>
    </div>
  );
}

function Approaches({ id, base, tl, now, onPick, picked, me }: { id: number; base: Risk; tl: Timeline | null; now: number; onPick: (a: Approach | null) => void; picked: number | null; me: { id: number; name: string } }) {
  const [hours, setHours] = useState(48);
  const [type, setType] = useState("all");
  const [r, setR] = useState<Risk>(base);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    if (hours === 48) {
      setR(base);
      return;
    }
    setBusy(true);
    insp.risk(id, hours).then(setR).catch(() => setR({ ...base, approaches: [] })).finally(() => setBusy(false));
  }, [hours, id, base]);
  const rows = r.approaches.filter((a) => type === "all" || kindGroup(a.kind) === type);
  return (
    <section className="panel overflow-hidden">
      <div className="flex flex-wrap items-center gap-3 p-5 pb-3">
        <h3 className="text-base font-semibold">Close approaches</h3>
        <div className="ml-auto flex flex-wrap gap-2 text-sm">
          {[24, 48, 168].map((h) => (
            <button key={h} type="button" className={`chip ${hours === h ? "chip-on" : ""}`} onClick={() => setHours(h)}>{h === 168 ? "7 days" : `${h} h`}</button>
          ))}
          <select className="input py-1 text-sm" value={type} onChange={(e) => setType(e.target.value)} aria-label="Object type">
            <option value="all">All objects</option><option value="satellite">Satellites</option><option value="rocket">Rocket bodies</option>
            <option value="debris">Debris</option><option value="other">Unknown</option>
          </select>
        </div>
      </div>
      {hours === 168 && <p className="px-5 pb-2 text-xs text-ink-2">7 days come from CelesTrak SOCRATES; 24 h and 48 h from this project's own screen.</p>}
      {busy ? <div className="p-5"><Loading /></div> : rows.length === 0 ? (
        <p className="m-5 mt-0 rounded-lg bg-[color:color-mix(in_srgb,var(--status-good)_14%,transparent)] p-4 font-semibold text-[color:var(--status-good)]">
          ✓ No close approaches within 5 km in the next {hours === 168 ? "7 days" : `${hours} h`}{type !== "all" ? " for this object type" : ""}
        </p>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-ink-2">
              <tr>
                <th className="px-5 py-2 font-medium">Other object</th><th className="px-3 py-2 font-medium">Closest approach</th>
                <th className="px-3 py-2 text-right font-medium">Miss</th><th className="px-3 py-2 text-right font-medium">Rel. speed</th>
                <th className="px-3 py-2 text-right font-medium">Pc <Info tip={COVARIANCE_TIP} /></th><th className="px-3 py-2 text-right font-medium">AI risk</th>
                <th className="px-5 py-2 font-medium">Advice</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((a) => (
                <FragmentRow key={`${a.norad_id}-${a.tca_utc}`} me={me} a={a} open={picked === a.norad_id} now={now} tl={tl}
                  onClick={() => onPick(picked === a.norad_id ? null : a)} />
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

function FragmentRow({ a, open, now, tl, onClick, me }: { a: Approach; open: boolean; now: number; tl: Timeline | null; onClick: () => void; me: { id: number; name: string } }) {
  return (
    <>
      <tr className={`cursor-pointer border-t border-white/5 hover:bg-white/[0.04] ${open ? "bg-white/[0.05]" : ""}`} onClick={onClick} aria-expanded={open}>
        <td className="px-5 py-2">
          <span title={KIND_LABEL[a.kind ?? "unknown"]} aria-hidden="true">{KIND_ICON[a.kind ?? "unknown"]}</span>{" "}
          <Link to={`/satellite/${a.norad_id}`} onClick={(e) => e.stopPropagation()} className="hover:underline">{a.name}</Link>{" "}
          <span className="tabular text-xs text-ink-2">{a.norad_id}</span>
        </td>
        <td className="tabular px-3 py-2">{timeUtc(a.tca_utc)} <span className="text-xs text-ink-2">· {countdown(Date.parse(a.tca_utc) - now)}</span></td>
        <td className="tabular px-3 py-2 text-right">{metres(a.miss_distance_km)}</td>
        <td className="tabular px-3 py-2 text-right">{a.relative_speed_km_s.toFixed(1)} km/s</td>
        <td className="tabular px-3 py-2 text-right">{oneIn(a.pc)}</td>
        <td className="tabular px-3 py-2 text-right">{a.ai_risk != null ? `${Math.round(a.ai_risk * 100)}%` : "—"}</td>
        <td className="px-5 py-2"><LevelBadge level={a.recommendation} /></td>
      </tr>
      {open && <tr><td colSpan={7} className="p-0"><PairDetail a={a} tl={tl} now={now} me={me} /></td></tr>}
    </>
  );
}

// ------------------------------------------------------------------------------------------------ nearest now, timeline chart

function NearestNow({ n }: { n: Nearest | null }) {
  return (
    <section className="panel p-5">
      <h3 className="text-base font-semibold">Nearest objects right now</h3>
      <p className="text-xs text-ink-2">Nearest now is not the same as closest approach in the future. Refreshes every 10 s.</p>
      {!n ? <Loading /> : (
        <table className="mt-2 w-full text-sm">
          <tbody>
            {n.objects.map((o) => (
              <tr key={o.norad_id} className="border-t border-white/5">
                <td className="py-1.5"><span aria-hidden="true" title={KIND_LABEL[o.kind ?? "unknown"]}>{KIND_ICON[o.kind ?? "unknown"]}</span> <Link to={`/satellite/${o.norad_id}`} className="hover:underline">{o.name}</Link></td>
                <td className="tabular py-1.5 text-right">{o.distance_km < 0.05 ? "docked" : o.distance_km < 1 ? metres(o.distance_km) : `${Math.round(o.distance_km).toLocaleString()} km`}</td>
                <td className="tabular py-1.5 pl-3 text-right text-ink-2">{o.relative_speed_km_s.toFixed(2)} km/s</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}

function DistanceChart({ tl }: { tl: Timeline }) {
  if (tl.series.length === 0) return null;
  const hrs = tl.primary_ecef_km.map((_, i) => (i * tl.step_min) / 60);
  return (
    <section className="panel p-5">
      <h3 className="text-base font-semibold">Distance to the riskiest objects, next 48 h</h3>
      <Plot
        height={300}
        ariaLabel="Distance to the top risky objects over the next 48 hours, log scale, with the danger distance and closest approaches marked"
        data={() => [
          ...tl.series.slice(0, 5).map((s, i) => ({
            type: "scatter", mode: "lines", name: s.name, x: hrs, y: s.distance_km, line: { color: SERIES[i], width: 1.6 },
            hovertemplate: `${s.name}<br>+%{x:.1f} h: %{y:.0f} km<extra></extra>`,
          })),
          {
            type: "scatter", mode: "markers", name: "Closest approach",
            x: tl.series.slice(0, 5).filter((s) => s.tca_utc).map((s) => (Date.parse(s.tca_utc!) - Date.parse(tl.start_utc)) / 3.6e6),
            y: tl.series.slice(0, 5).filter((s) => s.tca_utc).map((s) => Math.max(s.miss_distance_km ?? 0.001, 0.001)),
            marker: { size: 9, color: "#ffffff", symbol: "diamond" }, hovertemplate: "closest: %{y:.3f} km<extra></extra>",
          },
          {
            type: "scatter", mode: "lines", name: "Danger distance", x: [0, 48], y: [tl.danger_km, tl.danger_km],
            line: { color: "#ff4d5e", width: 2, dash: "dash" }, hovertemplate: `Manoeuvre-level Pc inside ${metres(tl.danger_km)}<extra></extra>`,
          },
        ]}
        layout={() => ({ xaxis: { title: { text: "Hours from now" }, range: [0, 48] }, yaxis: { title: { text: "Distance [km], log" }, type: "log" },
          legend: { orientation: "h", y: -0.25 }, margin: { l: 56, r: 10, t: 8, b: 40 } })}
      />
    </section>
  );
}

// ------------------------------------------------------------------------------------------------ PDF

async function downloadPdf(d: Details, r: Risk, tl: Timeline | null) {
  const { jsPDF } = await import("jspdf");
  const doc = new jsPDF({ unit: "mm", format: "a4" });
  let y = 16;
  const line = (txt: string, size = 10, bold = false) => {
    doc.setFont("helvetica", bold ? "bold" : "normal");
    doc.setFontSize(size);
    doc.text(txt, 14, y);
    y += size * 0.5 + 1.5;
  };
  line(`ASTRAVEX · Satellite Inspector`, 9);
  line(`${d.name} (NORAD ${d.norad_id})`, 16, true);
  line(`Owner ${d.owner ?? "?"} · ${d.kind ?? d.object_type ?? "?"} · launched ${d.launch_date ?? "?"} · ${d.orbit.regime} ${Math.round(d.orbit.perigee_km)}–${Math.round(d.orbit.apogee_km)} km, inc ${d.orbit.inclination_deg.toFixed(1)}°, period ${d.orbit.period_min.toFixed(1)} min`, 9);
  line(`TLE age ${d.tle_age_days.toFixed(1)} days${d.low_confidence ? " (LOW CONFIDENCE)" : ""}`, 9);
  y += 3;
  line(`48 h status: ${LEVEL[r.status].label}`, 13, true);
  line(r.n_close === 0 ? "No close approaches within 5 km in the next 48 h." :
    `Highest Pc ${oneIn(r.max_pc)} · ${r.n_close} approaches < 5 km · closest ${r.closest_km !== null ? metres(r.closest_km) : "-"}${r.worst ? ` · worst with ${r.worst.name} at ${timeUtc(r.worst.tca_utc)}` : ""}`, 10);
  y += 3;
  if (r.approaches.length) {
    line("Top close approaches", 11, true);
    doc.setFontSize(8.5);
    doc.setFont("helvetica", "bold");
    ["Other object", "TCA (UTC)", "Miss", "Speed", "Pc", "AI", "Advice"].forEach((h, i) => doc.text(h, [14, 78, 118, 136, 154, 176, 188][i], y));
    y += 5;
    doc.setFont("helvetica", "normal");
    for (const a of r.approaches.slice(0, 10)) {
      [a.name.slice(0, 34), timeUtc(a.tca_utc), metres(a.miss_distance_km), `${a.relative_speed_km_s.toFixed(1)}`, oneIn(a.pc).replace("1 in ", "1/"),
        a.ai_risk != null ? `${Math.round(a.ai_risk * 100)}%` : "-", LEVEL[a.recommendation].label].forEach((v, i) => doc.text(v, [14, 78, 118, 136, 154, 176, 188][i], y));
      y += 4.6;
    }
    y += 3;
  }
  if (tl && tl.series.length) {
    line("Distance to the riskiest objects (log km, next 48 h)", 11, true);
    const X0 = 22, W = 172, Y0 = y + 2, H = 60;
    const lg = (v: number) => Math.log10(Math.max(v, 0.01));
    const all = tl.series.flatMap((s) => s.distance_km.filter((v): v is number => v !== null));
    const lo = Math.floor(lg(Math.min(...all, tl.danger_km))), hi = Math.ceil(lg(Math.max(...all)));
    const py = (v: number) => Y0 + H - ((lg(v) - lo) / (hi - lo || 1)) * H;
    doc.setDrawColor(160);
    doc.rect(X0, Y0, W, H);
    doc.setFontSize(7);
    for (let e = lo; e <= hi; e++) doc.text(`${10 ** e >= 1 ? 10 ** e : (10 ** e).toFixed(2)}`, 14, py(10 ** e) + 1);
    const cols: [number, number, number][] = [[220, 40, 60], [230, 150, 20], [40, 140, 220], [140, 90, 220], [40, 170, 110]];
    tl.series.slice(0, 5).forEach((s, k) => {
      doc.setDrawColor(...cols[k]);
      let prev: [number, number] | null = null;
      s.distance_km.forEach((v, i) => {
        if (v === null) { prev = null; return; }
        const p: [number, number] = [X0 + (i / (s.distance_km.length - 1)) * W, py(v)];
        if (prev) doc.line(prev[0], prev[1], p[0], p[1]);
        prev = p;
      });
      doc.setTextColor(...cols[k]);
      doc.text(s.name.slice(0, 28), X0 + (k % 3) * 58, Y0 + H + 6 + Math.floor(k / 3) * 4);
    });
    doc.setTextColor(0);
    doc.setDrawColor(220, 40, 60);
    doc.setLineDashPattern([1.5, 1.5], 0);
    doc.line(X0, py(tl.danger_km), X0 + W, py(tl.danger_km));
    doc.setLineDashPattern([], 0);
    y = Y0 + H + 16;
  }
  doc.setFontSize(8);
  doc.setTextColor(110);
  doc.text(`Generated ${new Date().toISOString().slice(0, 16).replace("T", " ")} UTC. Sources: ${r.source}; elements from Space-Track.org / CelesTrak; catalogue CelesTrak SATCAT.`, 14, 285, { maxWidth: 182 });
  doc.text("Pc uses an assumed covariance (σ = 100/300/100 m radial/in-track/cross-track, 10 m hard-body radius); indicative, not operational.", 14, 290, { maxWidth: 182 });
  const scored = r.approaches.filter((a) => a.ai_risk != null).sort((a, b) => (b.ai_risk ?? 0) - (a.ai_risk ?? 0));
  const aiNote = (scored.length
    ? `The "AI" column on page 1 is the LightGBM bridge model's probability that each approach is high risk. Highest for ${d.name}: ` +
      `${Math.round((scored[0].ai_risk ?? 0) * 100)}% with ${scored[0].name} (miss ${metres(scored[0].miss_distance_km)}). `
    : `No approach of ${d.name} within the next 48 h needed an AI score. `) +
    "The other models need ESA's full CDM histories (covariances, tracking quality), which public TLE data does not contain, so only the bridge model, " +
    "trained on features a TLE screen can compute, scores live approaches. The recommendation itself comes from the physics Pc.";
  const { addModelPage } = await import("../lib/modelPdf");
  await addModelPage(doc, aiNote);
  doc.save(`astravex-${d.norad_id}-${new Date().toISOString().slice(0, 10)}.pdf`);
}

// ------------------------------------------------------------------------------------------------ page

export default function SatelliteInspector() {
  const { id: raw } = useParams();
  const id = Number(raw);
  const now = useNow(1000);
  const [d, setD] = useState<Details | null>(null);
  const [notFound, setNotFound] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [r, setR] = useState<Risk | null>(null);
  const [rErr, setRErr] = useState<string | null>(null);
  const [tl, setTl] = useState<Timeline | null>(null);
  const [near, setNear] = useState<Nearest | null>(null);
  const [picked, setPicked] = useState<Approach | null>(null);
  const [watching, setWatching] = useState<boolean | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const [loadMs, setLoadMs] = useState<number | null>(null);

  useEffect(() => {
    setD(null); setR(null); setTl(null); setNear(null); setPicked(null); setNotFound(false); setErr(null); setRErr(null); setLoadMs(null);
    if (!Number.isInteger(id) || id < 1) {
      setNotFound(true);
      return;
    }
    const t0 = performance.now();
    insp.details(id).then((x) => { setD(x); pushRecent(x.norad_id, x.name); })
      .catch((e) => (e instanceof ApiError && e.status === 404 ? setNotFound(true) : setErr(String(e.message ?? e))));
    insp.risk(id).then((x) => { setR(x); setLoadMs(performance.now() - t0); }).catch((e) => setRErr(String(e.message ?? e)));
    insp.watchlist().then((w) => setWatching(w.items.some((i) => i.norad_id === id))).catch(() => setWatching(false));
  }, [id]);

  useEffect(() => {
    if (!r) return;
    insp.timeline(id, picked?.norad_id).then(setTl).catch(() => undefined);
  }, [r, id, picked?.norad_id]);

  useEffect(() => {
    if (!d) return;
    let live = true;
    const load = () => insp.nearest(id).then((n) => live && setNear(n)).catch(() => undefined);
    load();
    const h = setInterval(load, 10000);
    return () => { live = false; clearInterval(h); };
  }, [d, id]);

  const jumpTo = useMemo(() => (picked && tl ? (Date.parse(picked.tca_utc) - Date.parse(tl.start_utc)) / 60000 / tl.step_min : null), [picked, tl]);

  const toggleWatch = async () => {
    setMsg(null);
    if (!apiKey.get()) {
      const k = window.prompt("Watching changes the server's watch list: enter the API key (SW5_API_KEY) once.");
      if (!k) return;
      apiKey.set(k.trim());
    }
    try {
      if (watching) await insp.unwatch(id); else await insp.watch(id);
      setWatching(!watching);
      setMsg(watching ? "Removed from the watch list." : "Watching: new Manoeuvre-level approaches will alert on Telegram and the bell.");
    } catch (e) {
      setMsg(e instanceof ApiError && (e.status === 401 || e.status === 403) ? "The API key was refused." : String((e as Error).message ?? e));
    }
  };

  const back = <Link to="/satellites" className="text-sm text-[color:var(--series-1)] hover:underline">← Back to Satellite Inspector</Link>;

  if (notFound) {
    return (
      <div className="space-y-5">
        {back}
        <section className="panel p-6">
          <h1 className="text-xl font-semibold">Satellite not found</h1>
          <p className="mt-1 text-sm text-ink-2">No tracked object has NORAD ID {raw}; try searching by name.</p>
          <div className="mt-4 max-w-xl"><SatSearch large /></div>
        </section>
      </div>
    );
  }

  return (
    <div className="space-y-5">
      {back}
      <div className="flex flex-wrap items-end gap-3">
        <h1 className="text-2xl font-semibold">Satellite Inspector: {d ? `${d.name} (${d.norad_id})` : `NORAD ${id}`}</h1>
        {d && (
          <div className="ml-auto flex flex-wrap gap-2">
            <button type="button" className={`btn ${watching ? "btn-secondary" : "btn-primary"} text-sm`} onClick={toggleWatch} disabled={watching === null}>
              {watching ? "★ Watching" : "☆ Watch this satellite"}
            </button>
            <button type="button" className="btn btn-secondary text-sm" disabled={!r} onClick={() => r && downloadPdf(d, r, tl).catch((e) => setMsg(String(e)))}>Download report (PDF)</button>
            <button type="button" className="btn btn-secondary text-sm" onClick={() => {
              try { navigator.clipboard.writeText(location.href).then(() => setMsg("Link copied."), () => setMsg(location.href)); } catch { setMsg(location.href); }
            }}>Copy link</button>
          </div>
        )}
      </div>
      {msg && <p className="text-sm text-ink-2" role="status">{msg}</p>}
      {err ? <ErrorBox error={err} /> : !d ? <Loading label="Loading satellite…" /> : <HeaderCard d={d} />}
      {rErr ? <ErrorBox error={rErr} /> : !r ? (
        <section className="panel p-5"><Loading label="Screening against every tracked object… (first time for this satellite takes up to ~30 s)" /></section>
      ) : (
        <>
          <RiskSummary r={r} now={now} />
          <Approaches id={id} base={r} tl={tl} now={now} picked={picked?.norad_id ?? null} onPick={setPicked} me={{ id, name: d?.name ?? `NORAD ${id}` }} />
          <div className="grid gap-5 xl:grid-cols-[3fr_2fr]">
            <section className="panel p-5">
              <h3 className="text-base font-semibold">3-D focus view</h3>
              <p className="mb-3 text-xs text-ink-2">Centred on this satellite; drag to orbit, scroll to zoom, play to watch the next 48 h.</p>
              {!tl ? <Loading /> : <Suspense fallback={<Loading />}><FocusView tl={tl} nearest={near} highlight={picked?.norad_id ?? null} jumpTo={jumpTo} primaryName={d?.name} primaryKind={d?.kind} /></Suspense>}
            </section>
            <NearestNow n={near} />
          </div>
          {tl && <DistanceChart tl={tl} />}
          <p className="text-xs text-ink-2">Source: {r.source}{r.computed_utc ? ` · screened ${timeUtc(r.computed_utc)}` : ""}{loadMs !== null ? ` · loaded in ${(loadMs / 1000).toFixed(1)} s` : ""}.</p>
        </>
      )}
    </div>
  );
}
