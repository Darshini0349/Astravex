// Side panel of the live sky: one satellite's catalogue facts, its live state along its track, and its predicted
// close approaches (this project's SGP4 screen against the active catalogue, or CelesTrak SOCRATES, which includes debris).
import { AiReasons, AiRisk, LIVE_LIMITS, LowConfidence, Updated, WindowPicker } from "./LiveBits";
import { useEffect, useState, type ReactNode } from "react";
import { api, type LiveConjunction, type LiveSatellite, type LiveScreen, type SatelliteTrack } from "../api";
import { fmtDate, fmtInt, fmtNum, fmtProb } from "../lib/format";
import { RegimeBadge } from "./OrbitRegime";
import { ErrorBox } from "./ui";

/** Loads both objects' TLEs into the Orbit lab form and screens them around the given time of closest approach. */
export type ScreenPair = (a: number, b: number, tcaUtc: string, what: string) => Promise<void>;

// CelesTrak SATCAT owner codes (the common ones; others are shown as the code)
const OWNERS: Record<string, string> = {
  US: "United States", PRC: "China", CIS: "Russia (CIS)", UK: "United Kingdom", FR: "France", GER: "Germany",
  IT: "Italy", SPN: "Spain", JPN: "Japan", IND: "India", ISRO: "India (ISRO)", CA: "Canada", AUS: "Australia",
  ESA: "European Space Agency", EUME: "EUMETSAT", EUTE: "Eutelsat", ISS: "International Space Station partners",
  SKOR: "South Korea", ROC: "Taiwan", ISRA: "Israel", BRAZ: "Brazil", ARGN: "Argentina", MEX: "Mexico",
  TURK: "Turkey", UAE: "United Arab Emirates", SAUD: "Saudi Arabia", EGYP: "Egypt", SAFR: "South Africa",
  NETH: "Netherlands", SWED: "Sweden", SWTZ: "Switzerland", NOR: "Norway", FIN: "Finland", DEN: "Denmark",
  POL: "Poland", LUXE: "Luxembourg", INDO: "Indonesia", THAI: "Thailand", SING: "Singapore", MALA: "Malaysia",
  KAZ: "Kazakhstan", UKR: "Ukraine", NZ: "New Zealand", VTNM: "Vietnam", PAKI: "Pakistan", IRAN: "Iran",
  SES: "SES", O3B: "O3b (SES)", ITSO: "Intelsat", IM: "Inmarsat", GLOB: "Globalstar", IRID: "Iridium",
  ORB: "ORBCOMM", NATO: "NATO",
};

// CelesTrak SATCAT launch-site codes (the common ones)
const SITES: Record<string, string> = {
  AFETR: "Cape Canaveral, USA", AFWTR: "Vandenberg, USA", WRAS: "Wallops, USA", KODAK: "Kodiak, USA",
  TYMSC: "Baikonur, Kazakhstan", PLMSC: "Plesetsk, Russia", KYMSC: "Kapustin Yar, Russia", VOSTO: "Vostochny, Russia",
  JSC: "Jiuquan, China", TSC: "Taiyuan, China", XSC: "Xichang, China", WSC: "Wenchang, China", YSLA: "Yellow Sea, China",
  SRILR: "Sriharikota, India", FRGUI: "Kourou, French Guiana", TNSTA: "Tanegashima, Japan", KSCUT: "Uchinoura, Japan",
  RLLB: "Mahia, New Zealand", NSC: "Naro, South Korea", YAVNE: "Palmachim, Israel", SEAL: "Sea Launch, Pacific",
  SEMLS: "Semnan, Iran",
};

const MIN = 60_000;
const HOUR = 3_600_000;
const DAY = 86_400_000;

const errorText = (e: unknown) => (e instanceof Error ? e.message : String(e));
const fmtKm = (km: number) => (km < 1 ? `${fmtNum(km * 1000, 0)} m` : `${fmtNum(km, km < 100 ? 2 : 0)} km`);
const utc = (ms: number) => `${new Date(ms).toISOString().slice(0, 19).replace("T", " ")} UTC`;

/** "in 2 h 14 min", relative to the (possibly fast-forwarded) globe time. */
export function fmtIn(ms: number): string {
  if (ms < 0) return "passed";
  const mins = Math.max(1, Math.round(ms / MIN));
  if (mins < 60) return `in ${mins} min`;
  const h = Math.floor(mins / 60);
  if (h < 24) return `in ${h} h${mins % 60 ? ` ${mins % 60} min` : ""}`;
  return `in ${Math.floor(h / 24)} d${h % 24 ? ` ${h % 24} h` : ""}`;
}

/** Track values at a moment, linearly interpolated; null outside the track. */
export function sampleTrack(tr: SatelliteTrack, ms: number) {
  const n = tr.alt_km.length;
  const fi = (ms - Date.parse(tr.start_utc)) / (tr.step_s * 1000);
  if (!(fi >= 0 && fi <= n - 1)) return null;
  const i = Math.min(Math.floor(fi), n - 2);
  const f = fi - i;
  const lerp = (a: number[]) => a[i] + (a[i + 1] - a[i]) * f;
  const jump = Math.abs(tr.lon_deg[i + 1] - tr.lon_deg[i]) > 180; // crossing the antimeridian
  return {
    alt: lerp(tr.alt_km),
    speed: lerp(tr.speed_km_s),
    lat: lerp(tr.lat_deg),
    lon: jump ? tr.lon_deg[f < 0.5 ? i : i + 1] : lerp(tr.lon_deg),
    sunlit: lerp(tr.shadow_km) > 0, // to the second, where the nearest sample could be half a step out
  };
}

function timeInOrbit(launch: string | null, ms: number): { text: string; days: number } | null {
  const t0 = launch ? Date.parse(`${launch}T00:00:00Z`) : NaN;
  if (!Number.isFinite(t0) || ms < t0) return null;
  const a = new Date(t0);
  const anniversary = (y: number) => Date.UTC(a.getUTCFullYear() + y, a.getUTCMonth(), a.getUTCDate());
  let years = new Date(ms).getUTCFullYear() - a.getUTCFullYear();
  if (anniversary(years) > ms) years -= 1;
  const days = Math.floor((ms - anniversary(years)) / DAY);
  const parts = [years > 0 ? `${years} year${years === 1 ? "" : "s"}` : "", `${days} day${days === 1 ? "" : "s"}`];
  return { text: parts.filter(Boolean).join(" "), days: (ms - t0) / DAY };
}

// Orbits since launch: the TLE's own revolution count at its epoch (the field wraps at 100,000) plus those since.
// Falls back to days x today's rate, which overcounts objects that used to fly higher.
function orbitCount(sat: LiveSatellite, ms: number, days: number): number {
  const estimate = days * sat.revs_per_day;
  const line2 = sat.tle.split("\n").find((l) => l.startsWith("2 "));
  const rev = line2 ? Number(line2.slice(63, 68)) : NaN;
  if (!(rev > 0)) return estimate;
  const sinceEpoch = ((ms - Date.parse(sat.epoch_utc)) / DAY) * sat.revs_per_day;
  const count = rev + 100_000 * Math.round((estimate - sinceEpoch - rev) / 100_000) + sinceEpoch;
  return Math.abs(count - estimate) <= 0.25 * estimate ? count : estimate;
}

const fmtAge = (ms: number) => (ms < HOUR ? `${Math.max(1, Math.round(ms / MIN))} min` : ms < 2 * DAY ? `${fmtNum(ms / HOUR, 0)} h` : `${fmtNum(ms / DAY, 0)} days`);
const hemi = (x: number, pos: string, neg: string) => `${fmtNum(Math.abs(x), 1)}° ${x >= 0 ? pos : neg}`;

function Fact({ label, value, detail }: { label: string; value: ReactNode; detail?: ReactNode }) {
  return (
    <div className="rounded-lg border border-line px-3 py-2">
      <dt className="text-[0.65rem] font-medium uppercase tracking-[0.08em] text-ink-2">{label}</dt>
      <dd className="tabular mt-0.5 text-base font-semibold leading-snug">{value}</dd>
      {detail && <dd className="text-xs text-ink-2">{detail}</dd>}
    </div>
  );
}

function Pill({ children, colour }: { children: ReactNode; colour?: string }) {
  const c = colour ?? "var(--ink-2)";
  return (
    <span
      className="inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs font-medium"
      style={{ color: c, background: `color-mix(in srgb, ${c} 14%, transparent)`, boxShadow: `inset 0 0 0 1px color-mix(in srgb, ${c} 40%, transparent)` }}
    >
      {children}
    </span>
  );
}

/** Colour of a predicted approach: critical under 1 km or Pc >= 1e-4, warning under 5 km. */
const severity = (km: number, pc: number | null) =>
  km < 1 || (pc ?? 0) >= 1e-4 ? "var(--status-critical)" : km < 5 ? "var(--status-warning)" : "var(--ink-2)";

function ApproachRow({ name, orbit, tcaMs, simMs, km, speed, pc, pcLabel, busy, onOpen, lowAges, ai, aiReasons }: {
  lowAges?: (number | null | undefined)[] | null;
  ai?: number | null;
  aiReasons?: string[];
  name: string;
  orbit: LiveConjunction["orbit_1"];
  tcaMs: number;
  simMs: number;
  km: number;
  speed: number;
  pc: number | null;
  pcLabel: string;
  busy: boolean;
  onOpen: () => void;
}) {
  return (
    <li className="rounded-lg border border-line px-3 py-2">
      <div className="flex items-center justify-between gap-2">
        <span className="flex min-w-0 items-center gap-1.5">
          <span className="inline-block h-2 w-2 shrink-0 rounded-full" style={{ background: severity(km, pc) }} aria-hidden="true" />
          <span className="truncate text-sm font-medium" title={name}>{name}</span>
          <RegimeBadge orbit={orbit} />
        </span>
        <span className="shrink-0 text-xs text-ink-2" title={utc(tcaMs)}>{fmtIn(tcaMs - simMs)}</span>
      </div>
      <div className="mt-1 flex flex-wrap items-center justify-between gap-x-3 gap-y-1 text-xs text-ink-2">
        <span className="tabular">
          <span className="font-semibold text-ink">{fmtKm(km)}</span> apart · {fmtNum(speed, 2)} km/s · {pcLabel} {pc !== null && pc < 1e-12 ? "< 10⁻¹²" : fmtProb(pc)}
        </span>
        <button type="button" onClick={onOpen} disabled={busy} className="font-medium text-[color:var(--series-1)] hover:underline disabled:opacity-60">
          {busy ? "Screening…" : "Encounter view →"}
        </button>
      </div>
      {(ai !== undefined && ai !== null) || lowAges ? (
        <div className="mt-1 flex flex-wrap items-center gap-2">
          <AiRisk p={ai} reasons={aiReasons} />
          {lowAges && <LowConfidence ages={lowAges} />}
        </div>
      ) : null}
      <AiReasons reasons={aiReasons} />
    </li>
  );
}

const LISTED = 10; // rows shown before "Show all"

function ShowAll({ count, open, onToggle }: { count: number; open: boolean; onToggle: () => void }) {
  if (count <= LISTED) return null;
  return (
    <button type="button" onClick={onToggle} aria-expanded={open} className="mt-1.5 text-xs text-ink-2 underline underline-offset-2 hover:text-ink">
      {open ? `Show only the ${LISTED} closest` : `Show all ${fmtInt(count)}`}
    </button>
  );
}

function Approaches({ sat, simMs, onScreenPair }: { sat: LiveSatellite; simMs: number; onScreenPair: ScreenPair }) {
  const [tab, setTab] = useState<"ours" | "socrates">("ours");
  const [screen, setScreen] = useState<{ id: number; data?: LiveScreen; error?: string } | null>(null);
  const [soc, setSoc] = useState<{ id: number; data?: LiveConjunction[]; fetched?: string; error?: string } | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [pairError, setPairError] = useState<string | null>(null);
  const [allOurs, setAllOurs] = useState(false);
  const [allSoc, setAllSoc] = useState(false);
  const [win, setWin] = useState(48); // hours: 24, 48 (default) or 168
  const id = sat.norad_id;
  const pickWindow = (h: number) => {
    setWin(h);
    if (h > 48) setTab("socrates"); // our SGP4 screen covers up to 48 h; the 7-day list is SOCRATES'
  };

  useEffect(() => {
    let live = true;
    setScreen({ id });
    setPairError(null);
    setAllOurs(false);
    setAllSoc(false);
    const t = window.setTimeout(() => {
      api.liveScreen(id, Math.min(win, 48))
        .then((data) => live && setScreen({ id, data }))
        .catch((e) => live && setScreen({ id, error: errorText(e) }));
    }, 250); // a quick run of clicks screens only the last satellite
    return () => {
      live = false;
      window.clearTimeout(t);
    };
  }, [id, win]);

  useEffect(() => {
    if (tab !== "socrates") return;
    let live = true;
    setSoc({ id });
    api.liveConjunctions(100, id)
      .then((r) => live && setSoc({ id, data: r.items, fetched: r.fetched_utc }))
      .catch((e) => live && setSoc({ id, error: errorText(e) }));
    return () => {
      live = false;
    };
  }, [id, tab]);

  const open = async (key: string, other: number, tcaUtc: string, what: string) => {
    setBusy(key);
    setPairError(null);
    try {
      await onScreenPair(id, other, tcaUtc, what);
    } catch (e) {
      setPairError(errorText(e));
    } finally {
      setBusy(null);
    }
  };

  const ours = screen?.id === id ? screen : null;
  const closest = ours?.data?.approaches[0];
  const found = ours?.data ? `${ours.data.complete ? "" : "at least "}${fmtInt(ours.data.found)} approach${ours.data.found === 1 ? "" : "es"}` : "";
  return (
    <section aria-label="Predicted close approaches">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h4 className="text-sm font-semibold">Upcoming close approaches</h4>
        <WindowPicker value={win} onChange={pickWindow} />
        <div className="segmented flex text-xs" role="group" aria-label="Source of the predictions">
          {([["ours", "Our prediction"], ["socrates", "SOCRATES"]] as const).map(([k, label]) => (
            <button key={k} type="button" aria-pressed={tab === k} onClick={() => setTab(k)} className={`px-2.5 py-1 ${tab === k ? "font-medium text-ink" : "text-ink-2 hover:text-ink"}`}>
              {label}
            </button>
          ))}
        </div>
      </div>

      {tab === "ours" && (
        <div className="mt-2">
          {!ours || (!ours.data && !ours.error) ? (
            <p className="text-sm text-ink-2" aria-live="polite">Screening it against the whole catalogue for the next {Math.min(win, 48)} hours with this project's SGP4 engine…</p>
          ) : ours.error ? (
            <ErrorBox error={ours.error} />
          ) : ours.data ? (
            <>
              {win > 48 && <p className="mb-1 text-xs text-ink-2">Our SGP4 screen covers up to 48 h; the SOCRATES tab lists the full 7 days.</p>}
              <Updated what="orbit elements" iso={ours.data.catalog_fetched_utc} />
              <p className="text-sm" aria-live="polite">
                {closest ? (
                  <>
                    <span className="font-semibold">{found.charAt(0).toUpperCase() + found.slice(1)}</span> within {fmtNum(ours.data.report_km, 0)} km in the next {fmtNum(ours.data.duration_h, 0)} hours. Closest: <span className="font-semibold">{fmtKm(closest.miss_distance_km)}</span> from {closest.name}, {fmtIn(Date.parse(closest.tca_utc) - simMs)}.
                  </>
                ) : (
                  `Nothing in the catalogue comes within ${fmtNum(ours.data.report_km, 0)} km of it in the next ${fmtNum(ours.data.duration_h, 0)} hours.`
                )}
              </p>
              {ours.data.approaches.length > 0 && (
                <ul className="mt-2 flex flex-col gap-1.5">
                  {(allOurs ? ours.data.approaches : ours.data.approaches.slice(0, LISTED)).map((a) => {
                    const key = `ours-${a.norad_id}-${a.tca_utc}`;
                    return (
                      <ApproachRow
                        key={key} name={a.name} orbit={a.orbit} tcaMs={Date.parse(a.tca_utc)} simMs={simMs}
                        km={a.miss_distance_km} speed={a.relative_speed_km_s} pc={a.pc_assumed_covariance} pcLabel="Pc" busy={busy === key}
                        lowAges={a.low_confidence ? [a.tle_age_days, null] : null} ai={a.ai_risk} aiReasons={a.ai_reasons}
                        onOpen={() => void open(key, a.norad_id, a.tca_utc, `This project's SGP4 screen of the active catalogue predicted ${fmtKm(a.miss_distance_km)} at ${utc(Date.parse(a.tca_utc))}.`)}
                      />
                    );
                  })}
                </ul>
              )}
              <ShowAll count={ours.data.approaches.length} open={allOurs} onToggle={() => setAllOurs((v) => !v)} />
              {ours.data.flying_together.length > 0 && (
                <p className="mt-2 text-xs text-ink-2">
                  Flying together with it (docked or in formation, under 50 m/s apart):{" "}
                  {ours.data.flying_together.slice(0, 4).map((f) => `${f.name} (${fmtKm(f.min_distance_km)})`).join(", ")}
                  {ours.data.flying_together.length > 4 ? ` and ${ours.data.flying_together.length - 4} more` : ""}.
                </p>
              )}
              <p className="mt-2 text-xs text-ink-2">{ours.data.note}</p>
              <p className="mt-1 text-xs text-ink-2">{LIVE_LIMITS}</p>
            </>
          ) : null}
        </div>
      )}

      {tab === "socrates" && (
        <div className="mt-2">
          {!soc || soc.id !== id || (!soc.data && !soc.error) ? (
            <p className="text-sm text-ink-2" aria-live="polite">Loading CelesTrak SOCRATES (the first time this downloads its full 7-day list, about 20 MB)…</p>
          ) : soc.error ? (
            <ErrorBox error={soc.error} />
          ) : soc.data && soc.data.filter((c) => Date.parse(c.tca_utc) <= Date.now() + win * 3_600_000).length ? (
            <>
              <Updated what="SOCRATES" iso={soc.fetched} />
              <ul className="flex flex-col gap-1.5">
                {(() => { const inWin = soc.data.filter((c) => Date.parse(c.tca_utc) <= Date.now() + win * 3_600_000); return allSoc ? inWin : inWin.slice(0, LISTED); })().map((c) => {
                  const first = c.norad_id_1 === id;
                  const other = first ? c.norad_id_2 : c.norad_id_1;
                  const key = `soc-${other}-${c.tca_utc}`;
                  return (
                    <ApproachRow
                      key={key} name={first ? c.name_2 : c.name_1} orbit={first ? c.orbit_2 : c.orbit_1} tcaMs={Date.parse(c.tca_utc)} simMs={simMs}
                      km={c.min_range_km} speed={c.relative_speed_km_s} pc={c.max_prob} pcLabel="max Pc" busy={busy === key}
                      lowAges={c.low_confidence ? [c.tle_age_days_1, c.tle_age_days_2] : null}
                      onOpen={() => void open(key, other, c.tca_utc, `SOCRATES predicted a minimum range of ${fmtKm(c.min_range_km)} at ${utc(Date.parse(c.tca_utc))} (max Pc ${fmtProb(c.max_prob)}). SOCRATES ran on older TLEs, so today's elements can put the miss kilometres away.`)}
                    />
                  );
                })}
              </ul>
              <ShowAll count={soc.data.length} open={allSoc} onToggle={() => setAllSoc((v) => !v)} />
              <p className="mt-2 text-xs text-ink-2">
                CelesTrak SOCRATES, fetched {fmtDate(soc.fetched)}: its screen of every catalogued object, debris included, over the next 7 days, highest maximum probability first. Its probabilities are CelesTrak's, not this project's model.
              </p>
            </>
          ) : (
            <p className="text-sm text-ink-2">SOCRATES lists no upcoming conjunction for this object in the next 7 days.</p>
          )}
        </div>
      )}
      {pairError && (
        <div className="mt-2">
          <ErrorBox error={pairError} />
        </div>
      )}
    </section>
  );
}

export function SatelliteDetails({ sat, simMs, colour, onClose, onZoom, onScreenPair }: {
  sat: LiveSatellite;
  simMs: number;
  colour: string;
  onClose: () => void;
  onZoom: () => void;
  onScreenPair: ScreenPair;
}) {
  const live = sampleTrack(sat.track, simMs) ?? {
    alt: sat.state.alt_km, speed: sat.state.speed_km_s, lat: sat.state.lat_deg, lon: sat.state.lon_deg, sunlit: sat.state.sunlit,
  };
  const o = sat.orbit;
  const debris = sat.object_type === "Debris"; // its launch date is its parent's: it may have broken off much later
  // height above the ground over the coming orbit, from the same propagation as "Altitude"; the catalogue's
  // perigee and apogee are measured from the equator's radius, and the ground is up to 21 km lower towards the poles
  const lowest = Math.min(...sat.track.alt_km);
  const highest = Math.max(...sat.track.alt_km);
  const age = timeInOrbit(sat.launch_date, simMs);
  const owner = sat.owner ? (OWNERS[sat.owner] ? `${OWNERS[sat.owner]} (${sat.owner})` : sat.owner) : "—";
  const site = sat.launch_site ? (SITES[sat.launch_site] ? `${SITES[sat.launch_site]} (${sat.launch_site})` : sat.launch_site) : "—";
  const id = sat.norad_id;
  return (
    <aside aria-label={`Details of ${sat.name}`} className="flex flex-col gap-4">
      <header>
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <p className="text-xs font-medium uppercase tracking-[0.08em] text-ink-2">NORAD {id}</p>
            <h3 className="truncate text-lg font-semibold leading-tight" title={sat.name} style={{ color: colour }}>{sat.name}</h3>
          </div>
          <div className="flex shrink-0 gap-1">
            <button type="button" onClick={onZoom} className="rounded-md border border-line px-2 py-1 text-xs text-ink-2 hover:text-ink">Zoom to it</button>
            <button type="button" onClick={onClose} aria-label="Close the details" className="rounded-md border border-line px-2 py-1 text-xs text-ink-2 hover:text-ink">✕</button>
          </div>
        </div>
        <div className="mt-2 flex flex-wrap gap-1.5">
          <RegimeBadge orbit={o} size="md" />
          {sat.object_type && <Pill>{sat.object_type}</Pill>}
          {sat.ops_status && <Pill colour={sat.ops_status === "Operational" ? "var(--status-good)" : undefined}>{sat.ops_status}</Pill>}
          <Pill colour={live.sunlit ? "var(--series-4)" : "var(--series-7)"}>{live.sunlit ? "☀ In sunlight" : "☾ In Earth's shadow"}</Pill>
        </div>
      </header>

      <dl className="grid grid-cols-2 gap-2">
        <Fact label="Altitude" value={`${fmtInt(live.alt)} km`} detail={`over ${hemi(live.lat, "N", "S")}, ${hemi(live.lon, "E", "W")}`} />
        <Fact label="Speed" value={`${fmtNum(live.speed, 2)} km/s`} detail={`${fmtInt(live.speed * 3600)} km/h`} />
        <Fact label="One orbit" value={`${fmtNum(o.period_min, 1)} min`} detail={`${fmtNum(sat.revs_per_day, 2)} orbits a day`} />
        <Fact label="Lowest · highest" value={`${fmtInt(lowest)} · ${fmtInt(highest)} km`} detail={`over one orbit · inclination ${fmtNum(o.inclination_deg, 1)}°`} />
        <Fact
          label={debris ? "Since its launch" : "Time in orbit"}
          value={age ? age.text : "—"}
          detail={!age || !sat.launch_date ? "launch date not in the catalogue"
            : debris ? `parent launched ${sat.launch_date}; the piece may have broken off later`
            : `since ${sat.launch_date} · ≈${fmtInt(orbitCount(sat, simMs, age.days))} orbits`}
        />
        <Fact label="Elements" value={`${fmtAge(Math.abs(simMs - Date.parse(sat.epoch_utc)))} old`} detail={`TLE epoch ${fmtDate(sat.epoch_utc)}`} />
      </dl>

      <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-sm">
        <dt className="text-ink-2">International designator</dt>
        <dd className="tabular">{sat.intl_designator ?? "—"}</dd>
        <dt className="text-ink-2">Owner</dt>
        <dd>{owner}</dd>
        <dt className="text-ink-2">Launch site</dt>
        <dd>{site}</dd>
        <dt className="text-ink-2">Perigee · apogee</dt>
        <dd className="tabular" title="Mean orbit, measured from the Earth's equatorial radius as in CelesTrak's catalogue. The ground is up to 21 km lower towards the poles, so the height above the ground can fall outside this range.">
          {fmtInt(o.perigee_km)} · {fmtInt(o.apogee_km)} km <span className="text-ink-2">(catalogue)</span>
        </dd>
      </dl>

      <Approaches sat={sat} simMs={simMs} onScreenPair={onScreenPair} />

      <details className="text-xs text-ink-2">
        <summary className="cursor-pointer select-none">Elements (TLE) and sources</summary>
        <pre className="mt-2 overflow-x-auto rounded-md border border-line p-2 font-mono text-[0.7rem] text-ink">{sat.tle}</pre>
        <p className="mt-2">
          Elements: CelesTrak GP, fetched {fmtDate(sat.fetched_utc)}. Owner, launch and status: CelesTrak SATCAT. Position, speed and sunlight: this project's SGP4 engine (cylindrical Earth shadow).
        </p>
        <p className="mt-1 flex flex-wrap gap-x-3">
          <a className="text-[color:var(--series-1)] hover:underline" href={`https://celestrak.org/satcat/table-satcat.php?CATNR=${id}`} target="_blank" rel="noreferrer">CelesTrak record</a>
          <a className="text-[color:var(--series-1)] hover:underline" href={`https://www.n2yo.com/satellite/?s=${id}`} target="_blank" rel="noreferrer">N2YO</a>
          <a className="text-[color:var(--series-1)] hover:underline" href={`https://www.heavens-above.com/orbit.aspx?satid=${id}`} target="_blank" rel="noreferrer">Heavens-Above</a>
        </p>
      </details>
    </aside>
  );
}
