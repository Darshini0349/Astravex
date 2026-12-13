import { lazy, Suspense, useEffect, useMemo, useState, type FormEvent } from "react";
import { api, type ConjunctionRequest, type ConjunctionResponse, type LiveConjunction, type LiveConjunctions } from "../api";
import { DataTable } from "../components/DataTable";
import { EncounterView } from "../components/EncounterView";
import { OrbitBands, orbitLine, RegimeBadge } from "../components/OrbitRegime";
import { ErrorBoundary } from "../components/ErrorBoundary";
import { Plot } from "../components/Plot";
import { Card, ChartCard, ErrorBox, Field, inputClass, LegendKey, Loading, Notice, PageHeader, primaryButton, secondaryButton, StatTile } from "../components/ui";
import { fmtDate, fmtNum, fmtProb } from "../lib/format";
import { cssVar } from "../lib/theme";

const Globe = lazy(() => import("../components/Globe"));
const LiveSky = lazy(() => import("../components/LiveSky"));

interface Form {
  tleA: string;
  tleB: string;
  start: string;
  duration: string;
  step: string;
  sigR: string;
  sigT: string;
  sigN: string;
  hbrM: string;
}
const EMPTY: Form = { tleA: "", tleB: "", start: "", duration: "24", step: "60", sigR: "0.1", sigT: "0.3", sigN: "0.1", hbrM: "10" };
const OBJECT_COLOURS = ["var(--series-1)", "var(--series-2)"];

const fmtKm = (km: number) => (km < 1 ? `${fmtNum(km * 1000, 0)} m` : `${fmtNum(km, km < 100 ? 2 : 0)} km`);
const toMs = (iso: string) => Date.parse(/Z|[+-]\d\d:\d\d$/.test(iso) ? iso : `${iso}Z`);
const fmtUtc = (iso: string) => new Date(toMs(iso)).toISOString().slice(0, 23).replace("T", " ");
const signedKm = (x: number) => {
  const s = fmtKm(Math.abs(x));
  return x < 0 && /[1-9]/.test(s) ? `−${s}` : s;
};

function toRequest(f: Form): ConjunctionRequest {
  const n = (v: string, name: string) => {
    const x = Number(v);
    if (v.trim() === "" || !Number.isFinite(x)) throw new Error(`${name} must be a number`);
    return x;
  };
  let start: string | null = null;
  if (f.start.trim()) {
    const s = f.start.trim();
    if (Number.isNaN(toMs(s))) throw new Error("start must be an ISO 8601 UTC time, e.g. 2026-12-05T12:00:00Z");
    start = /Z|[+-]\d\d:\d\d$/.test(s) ? s : `${s}Z`;
  }
  return {
    tle_a: f.tleA,
    tle_b: f.tleB,
    start_utc: start,
    duration_h: n(f.duration, "duration"),
    step_s: n(f.step, "screening step"),
    sigma_rtn_km: [n(f.sigR, "radial sigma"), n(f.sigT, "in-track sigma"), n(f.sigN, "cross-track sigma")],
    hard_body_radius_km: n(f.hbrM, "hard-body radius") / 1000,
  };
}

const isoSeconds = (ms: number) => new Date(ms).toISOString().slice(0, 19) + "Z";

/** Fetches today's public TLEs (CelesTrak GP) and upcoming conjunctions (CelesTrak SOCRATES) into the form. */
function LivePanel({ busy, onLoad }: { busy: boolean; onLoad: (tleA: string, tleB: string, start: string, durationH: number, stepS: number, note: string, autoRun?: boolean) => void }) {
  const [idA, setIdA] = useState("25544");
  const [idB, setIdB] = useState("48274");
  const [loading, setLoading] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [list, setList] = useState<LiveConjunctions | null>(null);

  const fetchPair = async (a: number, b: number, start: string, durationH: number, stepS: number, what: string, autoRun = false) => {
    const [ta, tb] = await Promise.all([api.liveTle(a), api.liveTle(b)]);
    onLoad(ta.tle, tb.tle, start, durationH, stepS,
      `Live TLEs from CelesTrak (fetched ${fmtDate(ta.fetched_utc)}): ${ta.name} epoch ${fmtDate(ta.epoch_utc)}, ${tb.name} epoch ${fmtDate(tb.epoch_utc)}. ${what}`, autoRun);
  };

  const run = async (label: string, fn: () => Promise<void>) => {
    setError(null);
    setLoading(label);
    try {
      await fn();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(null);
    }
  };

  const loadIds = (e: FormEvent) => {
    e.preventDefault();
    const a = Number(idA), b = Number(idB);
    if (!Number.isInteger(a) || !Number.isInteger(b) || a < 1 || b < 1) {
      setError("NORAD catalogue numbers must be positive whole numbers");
      return;
    }
    const now = Date.now();
    void run("tle", () => fetchPair(a, b, isoSeconds(now - (now % 60000)), 24, 60, "Window: the next 24 hours."));
  };

  const pick = (c: LiveConjunction) =>
    run(`row-${c.norad_id_1}-${c.norad_id_2}`, () =>
      fetchPair(c.norad_id_1, c.norad_id_2, isoSeconds(toMs(c.tca_utc) - 3600000), 2, 10,
        `Window: 1 hour either side of the SOCRATES TCA ${fmtUtc(c.tca_utc)} (SOCRATES min range ${fmtKm(c.min_range_km)}). Screened automatically: see the encounter view below. SOCRATES ran on older TLEs; with today's TLEs the miss distance can differ by kilometres (TLE errors grow by roughly 1–3 km per day, and satellites manoeuvre).`, true));

  return (
    <Card className="mb-6">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="text-base font-semibold">Live data from CelesTrak</h2>
        <span className="rounded-full border border-line px-2 py-0.5 text-xs text-ink-2">public orbit data · not an ML-model input</span>
      </div>
      <p className="mt-0.5 text-sm text-ink-2">
        Load today's TLEs of any two catalogued objects, or pick one of the upcoming close approaches that CelesTrak SOCRATES has found. Needs an internet connection.
      </p>
      <form onSubmit={loadIds} className="mt-3 flex flex-wrap items-end gap-4">
        <Field label="Object A: NORAD ID" hint="25544 = ISS">
          <input className={`${inputClass} w-32`} value={idA} onChange={(e) => setIdA(e.target.value)} inputMode="numeric" />
        </Field>
        <Field label="Object B: NORAD ID" hint="48274 = Tiangong">
          <input className={`${inputClass} w-32`} value={idB} onChange={(e) => setIdB(e.target.value)} inputMode="numeric" />
        </Field>
        <button type="submit" className={primaryButton} disabled={busy || loading !== null}>
          {loading === "tle" ? "Fetching…" : "Fetch today's TLEs"}
        </button>
        <button type="button" className={secondaryButton} disabled={busy || loading !== null}
          onClick={() => run("list", async () => setList(await api.liveConjunctions(15)))}>
          {loading === "list" ? "Loading…" : list ? "Refresh upcoming conjunctions" : "Show upcoming conjunctions"}
        </button>
      </form>
      {error && (
        <div className="mt-4">
          <ErrorBox error={error} />
        </div>
      )}
      {list && (
        <div className="mt-4">
          <p className="text-xs text-ink-2">
            {list.source}, fetched {fmtDate(list.fetched_utc)}. {list.note} Click a row to load that pair.
          </p>
          <div className="mt-2 overflow-x-auto">
            <DataTable
              rows={list.items}
              rowKey={(c) => `${c.norad_id_1}-${c.norad_id_2}-${c.tca_utc}`}
              caption="Upcoming conjunctions from CelesTrak SOCRATES"
              empty="SOCRATES lists no upcoming conjunctions right now."
              onRowClick={(c) => void pick(c)}
              columns={[
                { key: "a", header: "Object 1", cell: (c) => <span className="inline-flex items-center gap-2">{`${c.name_1} (${c.norad_id_1})`}<RegimeBadge orbit={c.orbit_1} /></span> },
                { key: "b", header: "Object 2", cell: (c) => <span className="inline-flex items-center gap-2">{`${c.name_2} (${c.norad_id_2})`}<RegimeBadge orbit={c.orbit_2} /></span> },
                { key: "t", header: "TCA (UTC)", cell: (c) => <span className="tabular">{fmtUtc(c.tca_utc).slice(0, 19)}</span> },
                { key: "r", header: "Min range", numeric: true, cell: (c) => fmtKm(c.min_range_km) },
                { key: "v", header: "Relative speed", numeric: true, cell: (c) => `${fmtNum(c.relative_speed_km_s, 2)} km/s` },
                { key: "p", header: "SOCRATES max Pc", numeric: true, cell: (c) => (loading === `row-${c.norad_id_1}-${c.norad_id_2}` ? "loading…" : fmtProb(c.max_prob)) },
              ]}
            />
          </div>
        </div>
      )}
    </Card>
  );
}

function SeparationChart({ res }: { res: ConjunctionResponse }) {
  const t0 = toMs(res.window.start_utc);
  const sep = useMemo(() => {
    const [a, b] = res.tracks.objects;
    return res.tracks.times_utc.map((t, i) => {
      const p = a.ecef_km[i];
      const q = b.ecef_km[i];
      return { h: (toMs(t) - t0) / 3.6e6, d: Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) };
    });
  }, [res, t0]);
  const tcas = res.approaches.map((a, i) => ({ i, h: (toMs(a.tca_utc) - t0) / 3.6e6, d: a.miss_distance_km }));
  const data = () => [
    {
      type: "scatter", mode: "lines", name: "Separation",
      x: sep.map((s) => s.h), y: sep.map((s) => Math.max(s.d, 1e-3)),
      line: { color: cssVar("--series-1"), width: 2 },
      customdata: sep.map((s) => fmtKm(s.d)),
      hovertemplate: "%{x:.2f} h: %{customdata}<extra></extra>",
    },
    {
      type: "scatter", mode: "markers+text", name: "Closest approaches",
      x: tcas.map((t) => t.h), y: tcas.map((t) => Math.max(t.d, 1e-3)),
      text: tcas.map((t) => `TCA ${t.i + 1}`), textposition: "top center", textfont: { size: 11, color: cssVar("--ink-2") },
      marker: { size: 10, color: cssVar("--ink"), line: { color: cssVar("--surface"), width: 2 } },
      customdata: tcas.map((t) => fmtKm(t.d)),
      hovertemplate: "%{text}: %{customdata} at %{x:.3f} h<extra></extra>",
    },
  ];
  const layout = () => ({
    xaxis: { title: { text: "Hours from the window start" }, zeroline: false },
    yaxis: { title: { text: "Separation [km], log scale" }, type: "log", dtick: 1, zeroline: false },
    margin: { l: 64, r: 16, t: 18, b: 44 },
  });
  return (
    <ChartCard
      title="Separation over the window"
      subtitle="Distance between the two objects on the track grid; the refined closest approaches fall between grid points."
      legend={
        <>
          <LegendKey color="var(--series-1)" label="Separation (track grid)" shape="line" />
          <LegendKey color="var(--ink)" label="Refined closest approach" shape="dot" />
        </>
      }
      chart={<Plot data={data} layout={layout} height={360} ariaLabel="Separation between the two objects against time, log scale, with the closest approaches marked" />}
      table={
        <DataTable
          rows={sep.filter((_, i) => i % Math.max(1, Math.ceil(sep.length / 200)) === 0)}
          rowKey={(s) => s.h}
          columns={[
            { key: "h", header: "Hours", numeric: true, cell: (s) => fmtNum(s.h, 3) },
            { key: "d", header: "Separation", numeric: true, cell: (s) => fmtKm(s.d) },
          ]}
        />
      }
    />
  );
}

function Results({ res }: { res: ConjunctionResponse }) {
  return (
    <section className="mt-8 flex flex-col gap-6" aria-live="polite">
      <EncounterView res={res} names={res.objects.map((o) => o.name)} colours={OBJECT_COLOURS} />
      <div className="grid gap-4 md:grid-cols-3">
        {res.objects.map((o, i) => (
          <StatTile
            key={i}
            label={`Object ${i === 0 ? "A" : "B"} · NORAD ${o.norad_id}`}
            value={
              <span className="flex items-center gap-2 text-lg">
                <span className="inline-block h-1 w-5 shrink-0 rounded" style={{ background: OBJECT_COLOURS[i] }} aria-hidden="true" />
                <span className="truncate">{o.name}</span>
                <RegimeBadge orbit={o.orbit} size="md" />
              </span>
            }
            detail={
              <>
                {`TLE epoch ${fmtDate(o.epoch_utc)}`}
                {o.orbit && <span className="tabular mt-0.5 block">{orbitLine(o.orbit)}</span>}
              </>
            }
          />
        ))}
        <StatTile label="Screening window" value={`${fmtNum(res.window.duration_h, 1)} h`} detail={`from ${fmtDate(res.window.start_utc)}, step ${fmtNum(res.window.step_s, 0)} s`} />
      </div>

      <OrbitBands
        objects={res.objects}
        colours={OBJECT_COLOURS}
        encounterAltKm={res.approaches[0] ? Math.hypot(...res.approaches[0].ecef_a_km) - 6371 : null}
      />

      {res.warnings.length > 0 && (
        <Notice tone="warning" title="Check before relying on these numbers">
          <ul className="list-disc pl-5">
            {res.warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        </Notice>
      )}

      <Card>
        <h2 className="text-base font-semibold">Closest approaches</h2>
        <p className="mt-0.5 text-sm text-ink-2">
          Ordered by miss distance. Pc uses the assumed covariance below (TLEs carry none); the isotropic maximum is the worst case over all covariance sizes.
        </p>
        <div className="mt-3 overflow-x-auto">
          <DataTable
            rows={res.approaches}
            rowKey={(a) => a.tca_utc}
            caption="Closest approaches"
            empty="No local minimum of the separation inside the window."
            columns={[
              { key: "i", header: "#", numeric: true, cell: (a) => `TCA ${res.approaches.indexOf(a) + 1}` },
              { key: "t", header: "TCA (UTC)", cell: (a) => <span className="tabular">{fmtUtc(a.tca_utc)}</span> },
              { key: "d", header: "Miss distance", numeric: true, cell: (a) => fmtKm(a.miss_distance_km) },
              { key: "v", header: "Relative speed", numeric: true, cell: (a) => `${fmtNum(a.relative_speed_km_s * 1000, 0)} m/s` },
              { key: "rtn", header: "Radial / in-track / cross-track", numeric: true, cell: (a) => a.miss_rtn_km.map(signedKm).join(" / ") },
              { key: "pc", header: "Pc (assumed covariance)", numeric: true, cell: (a) => fmtProb(a.pc_assumed_covariance) },
              { key: "pmax", header: "Max Pc (isotropic)", numeric: true, cell: (a) => fmtProb(a.pc_max_isotropic) },
              { key: "f", header: "Flags", cell: (a) => <span className="text-xs text-ink-2">{a.at_window_edge ? "at the window edge" : ""}</span> },
            ]}
          />
        </div>
      </Card>

      <div className="grid gap-6 xl:grid-cols-2">
        <SeparationChart res={res} />
        <figure className="panel p-5 sm:p-6">
          <figcaption className="mb-3">
            <h2 className="text-base font-semibold">Orbits in 3-D</h2>
            <p className="mt-0.5 text-sm text-ink-2">Earth-fixed frame; dots mark where each track starts, white markers the closest approaches.</p>
            <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-ink-2">
              {res.objects.map((o, i) => (
                <LegendKey key={i} color={OBJECT_COLOURS[i]} label={o.name} shape="line" />
              ))}
            </div>
          </figcaption>
          <ErrorBoundary fallback={(e) => <Notice tone="warning" title="3-D view unavailable">{e.message}</Notice>}>
            <Suspense fallback={<Loading label="Loading the 3-D view…" />}>
              <Globe data={res} />
            </Suspense>
          </ErrorBoundary>
        </figure>
      </div>

      <Notice title="Assumptions">
        Covariance per object: σ = {res.assumptions.sigma_rtn_km.map((s) => fmtKm(s)).join(" / ")} (radial / in-track / cross-track); combined hard-body radius{" "}
        {fmtKm(res.assumptions.hard_body_radius_km)}; frame: {res.assumptions.frame}. {res.disclaimer}
      </Notice>
    </section>
  );
}

export default function OrbitLab({ toolOnly = false }: { toolOnly?: boolean } = {}) {
  const [form, setForm] = useState<Form>(EMPTY);
  const [note, setNote] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [res, setRes] = useState<ConjunctionResponse | null>(null);
  const set = (k: keyof Form) => (e: { target: { value: string } }) => setForm((f) => ({ ...f, [k]: e.target.value }));

  const loadExample = async () => {
    setError(null);
    try {
      const ex = await api.orbitalExample();
      setForm((f) => ({ ...f, tleA: ex.tle_a, tleB: ex.tle_b, start: ex.start_utc, duration: String(ex.duration_h) }));
      setNote(ex.note);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  // the example pair loads only on request ("Load the example pair"); a link /orbit?pair=A,B,TCA screens that pair
  useEffect(() => {
    const pair = new URLSearchParams(window.location.search).get("pair");
    if (!pair) return;
    const [a, b, tca] = pair.split(",");
    if (Number(a) && Number(b) && tca) void screenPair(Number(a), Number(b), decodeURIComponent(tca), "Opened from the live globe.").catch((e) => setError(e instanceof Error ? e.message : String(e)));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const runScreen = async (f: Form, scrollToEncounter = false) => {
    setError(null);
    let req: ConjunctionRequest;
    try {
      req = toRequest(f);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      return;
    }
    setBusy(true);
    try {
      setRes(await api.conjunction(req));
      if (scrollToEncounter) requestAnimationFrame(() => document.getElementById("encounter")?.scrollIntoView({ behavior: "smooth", block: "start" }));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const submit = (e: FormEvent) => {
    e.preventDefault();
    void runScreen(form);
  };

  const loadPair = (tleA: string, tleB: string, start: string, durationH: number, stepS: number, msg: string, autoRun?: boolean) => {
    const next = { ...form, tleA, tleB, start, duration: String(durationH), step: String(stepS) };
    setForm(next);
    setNote(msg);
    setRes(null);
    if (autoRun) void runScreen(next, true);
  };

  // from the live sky: today's TLEs of both objects, screened one hour either side of the predicted approach
  const screenPair = async (a: number, b: number, tcaUtc: string, what: string) => {
    const [ta, tb] = await Promise.all([api.liveTle(a), api.liveTle(b)]);
    loadPair(ta.tle, tb.tle, isoSeconds(toMs(tcaUtc) - 3600000), 2, 10,
      `Live TLEs from CelesTrak (fetched ${fmtDate(ta.fetched_utc)}): ${ta.name} epoch ${fmtDate(ta.epoch_utc)}, ${tb.name} epoch ${fmtDate(tb.epoch_utc)}. Window: 1 hour either side of ${fmtUtc(tcaUtc).slice(0, 19)} UTC. ${what}`, true);
  };

  return (
    <div>
      {!toolOnly && <PageHeader title="Pair screening" subtitle="Screen any two objects' public orbits with SGP4 for their closest approach and an indicative Pc." />}
      {!toolOnly && (
        <ErrorBoundary fallback={(e) => <Notice tone="warning" title="Live sky unavailable">{e.message}</Notice>}>
          <Suspense fallback={<Card className="mb-6"><Loading label="Loading the live sky…" /></Card>}>
            <LiveSky onScreenPair={screenPair} />
          </Suspense>
        </ErrorBoundary>
      )}
      <LivePanel busy={busy} onLoad={loadPair} />
      <form onSubmit={submit}>
        <Card>
          <div className="grid gap-4 lg:grid-cols-2">
            <Field label="Object A: TLE (two lines, optionally with a name line)">
              <textarea className={`${inputClass} font-mono text-xs`} rows={3} value={form.tleA} onChange={set("tleA")} spellCheck={false} maxLength={400} required />
            </Field>
            <Field label="Object B: TLE">
              <textarea className={`${inputClass} font-mono text-xs`} rows={3} value={form.tleB} onChange={set("tleB")} spellCheck={false} maxLength={400} required />
            </Field>
          </div>
          <div className="mt-4 flex flex-wrap items-end gap-4">
            <Field label="Window start (UTC, ISO 8601)" hint="blank: the epoch of TLE A">
              <input className={`${inputClass} w-60 font-mono text-xs`} value={form.start} onChange={set("start")} placeholder="2026-12-05T12:00:00Z" />
            </Field>
            <Field label="Duration [h]" hint="up to 168">
              <input className={`${inputClass} w-24`} value={form.duration} onChange={set("duration")} inputMode="decimal" />
            </Field>
            <Field label="Screening step [s]" hint="5 to 600">
              <input className={`${inputClass} w-24`} value={form.step} onChange={set("step")} inputMode="decimal" />
            </Field>
            <Field label="σ radial / in-track / cross-track [km]" hint="assumed, per object">
              <span className="flex gap-1">
                <input className={`${inputClass} w-20`} value={form.sigR} onChange={set("sigR")} inputMode="decimal" aria-label="radial sigma, km" />
                <input className={`${inputClass} w-20`} value={form.sigT} onChange={set("sigT")} inputMode="decimal" aria-label="in-track sigma, km" />
                <input className={`${inputClass} w-20`} value={form.sigN} onChange={set("sigN")} inputMode="decimal" aria-label="cross-track sigma, km" />
              </span>
            </Field>
            <Field label="Hard-body radius [m]" hint="combined">
              <input className={`${inputClass} w-24`} value={form.hbrM} onChange={set("hbrM")} inputMode="decimal" />
            </Field>
          </div>
          {note && <p className="mt-3 text-xs text-ink-2">{note}</p>}
          {error && (
            <div className="mt-4">
              <ErrorBox error={error} />
            </div>
          )}
          <div className="mt-4 flex flex-wrap gap-3">
            <button type="submit" className={primaryButton} disabled={busy || !form.tleA.trim() || !form.tleB.trim()}>
              {busy ? "Screening…" : "Screen the pair"}
            </button>
            <button type="button" className={secondaryButton} onClick={loadExample} disabled={busy}>
              Load the example pair
            </button>
          </div>
        </Card>
      </form>
      {res ? (
        <div className={busy ? "opacity-60 transition-opacity" : "transition-opacity"}>
          <Results res={res} />
        </div>
      ) : (
        <p className="mt-8 text-sm text-ink-2">Screen a pair to see its closest approaches, the separation over time and the orbits in 3-D.</p>
      )}
    </div>
  );
}
