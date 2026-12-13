// Mission control (the first page): live globe of every tracked object, real counts, the most urgent real alert and a
// 48 h time control. All numbers come from our API.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, NavLink, useLocation, useNavigate } from "react-router";
import { api, type LiveConjunction, type LiveSatellite } from "../api";
import { countdown, ist, metres, reportUrl, useNow, useReport48 } from "../lib/live";
import { KIND_HEX, LAYER_HEX, Globe } from "./Globe";
import { PreviewButton, specFromConj } from "../components/CollisionPreview";
import { catalogue, emit, mc, simNow, useMc, type Catalogue } from "./state";
import "./mission.css";

// ------------------------------------------------------------------------------------------------ icons (thin outline)

const I = {
  overview: "M3 12a9 9 0 1 0 18 0a9 9 0 1 0 -18 0M3.6 9h16.8M3.6 15h16.8M12 3a14 14 0 0 1 0 18M12 3a14 14 0 0 0 0 18",
  predictions: "M4 4l16 16M20 4L4 20M12 3v3M12 18v3M3 12h3M18 12h3",
  reports: "M14 3v4a1 1 0 0 0 1 1h4M17 21H7a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h7l5 5v11a2 2 0 0 1-2 2zM9 13h6M9 17h4",
  inspector: "M13 7l4-4l4 4l-4 4zM3 17l4-4l4 4l-4 4zM9.5 14.5l5-5M14 17a3 3 0 0 0 3-3M14 21a7 7 0 0 0 7-7",
  how: "M4 20V10M10 20V4M16 20v-7M22 20H2",
  intro: "M5 3l14 9l-14 9z",
  sat: "M13 7l4-4l4 4l-4 4zM3 17l4-4l4 4l-4 4zM9.5 14.5l5-5",
  debris: "M12 3a9 9 0 1 0 9 9M16 3l5 5M14 6l4 4M9 12h.01M13 15h.01M8 16h.01",
  alert: "M12 9v4M12 17h.01M10.3 3.9L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z",
  clock: "M12 7v5l3 3M3 12a9 9 0 1 0 18 0a9 9 0 1 0 -18 0",
  signal: "M4 20v-4M9 20v-8M14 20v-12M19 20V4",
  alt: "M12 3l7 18H5zM12 3v18",
  speed: "M12 13l4-4M3 12a9 9 0 1 1 18 0M12 13h.01",
  inc: "M4 20L20 4M4 20h10M10 20a6 6 0 0 0-1.8-4.3",
  period: "M12 7v5l3 2M4 12a8 8 0 1 0 2.3-5.7M4 4v4h4",
  x: "M6 6l12 12M18 6L6 18",
  target: "M12 3v3M12 18v3M3 12h3M18 12h3M12 8a4 4 0 1 0 0 8a4 4 0 1 0 0-8",
  back: "M11 5L4 12l7 7M20 5l-7 7l7 7",
  play: "M7 4l13 8L7 20z",
  pause: "M7 4h3v16H7zM14 4h3v16h-3z",
  next: "M5 5l9 7l-9 7zM18 5v14",
  cube: "M12 3l8 4.5v9L12 21l-8-4.5v-9zM12 12l8-4.5M12 12v9M12 12L4 7.5",
  full: "M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5",
  arrow: "M5 12h14M13 6l6 6l-6 6",
};
function Ic({ d, size = 18, className = "" }: { d: string; size?: number; className?: string }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" className={className} aria-hidden="true">
      <path d={d} />
    </svg>
  );
}

// ------------------------------------------------------------------------------------------------ top bar

function useHealth() {
  const [ok, setOk] = useState<boolean | null>(null);
  useEffect(() => {
    let alive = true;
    const check = () => api.health().then(() => alive && setOk(true), () => alive && setOk(false));
    check();
    const h = setInterval(check, 30_000);
    return () => { alive = false; clearInterval(h); };
  }, []);
  return ok;
}

function TopBar({ cat, high }: { cat: Catalogue | null; high: number | null }) {
  const now = useNow(1000);
  const ok = useHealth();
  const d = new Date(now);
  return (
    <header className="mc-top mc-glass">
      <Link to="/overview" className="mc-brand">
        <svg viewBox="0 0 48 48" width="40" height="40" aria-hidden="true">
          <ellipse cx="24" cy="24" rx="21" ry="8.5" transform="rotate(-28 24 24)" fill="none" stroke="#1E8FFF" strokeWidth="2.2" />
          <circle cx="24" cy="24" r="10" fill="none" stroke="#22D3EE" strokeWidth="2" />
          <circle cx="40" cy="13" r="2.4" fill="#F5F8FF" />
        </svg>
        <span>
          <b>ASTRAVEX</b>
          <small>Satellite Collision Predictor</small>
        </span>
      </Link>
      <span className="mc-live"><i />LIVE TRACKING</span>
      <div className="mc-stats">
        <div className="mc-stat"><Ic d={I.sat} size={26} className="text-[var(--blue-primary)]" /><span><b className="tabular">{cat ? cat.activeCount.toLocaleString() : "…"}</b><small>Active satellites</small></span></div>
        <div className="mc-stat"><Ic d={I.debris} size={26} className="text-[var(--orange)]" /><span><b className="tabular">{cat ? cat.debrisCount.toLocaleString() : "…"}</b><small>Debris</small></span></div>
        <Link to="/alerts" className="mc-stat"><Ic d={I.alert} size={26} className="text-[var(--red-alert)]" /><span><b className="tabular">{high ?? "…"}</b><small>High risk · 48 h</small></span></Link>
      </div>
      <div className="mc-clock">
        <Ic d={I.clock} size={26} className="text-[var(--blue-primary)]" />
        <span>
          <b className="tabular">UTC {d.toISOString().slice(11, 19)}</b>
          <small>{d.toLocaleDateString("en-GB", { timeZone: "UTC", day: "2-digit", month: "short", year: "numeric" })} · IST {d.toLocaleTimeString("en-GB", { timeZone: "Asia/Kolkata", hour12: false })}</small>
        </span>
      </div>
      <span className={`mc-online ${ok === false ? "off" : ""}`}>
        <Ic d={I.signal} size={18} />{ok === false ? "Offline" : "System Online"}<i />
      </span>
    </header>
  );
}

// ------------------------------------------------------------------------------------------------ left: nav, layers, legend

const NAV = [
  { to: "/overview", label: "Overview", icon: I.overview, end: true },
  { to: "/alerts", label: "Collision Predictions", icon: I.predictions },
  { to: "/reports", label: "Collision Reports", icon: I.reports },
  { to: "/satellites", label: "Satellite Inspector", icon: I.inspector },
  { to: "/evaluation", label: "Model evaluation", icon: I.reports },
  { to: "/how", label: "How it works", icon: I.how },
  { to: "/", label: "Intro", icon: I.intro, end: true },
];

function Sidebar() {
  const layers = useMc(() => mc.layers.join());
  const kinds = useMc(() => mc.kinds.join());
  void layers; void kinds;
  const toggle = (arr: boolean[], i: number) => { arr[i] = !arr[i]; emit(); };
  return (
    <aside className="mc-left">
      <nav className="mc-glass mc-nav" aria-label="Main">
        {NAV.map((n) => (
          <NavLink key={n.to} to={n.to} end={n.end} className={({ isActive }) => `mc-nav-item ${isActive ? "active" : ""}`} title={n.label}>
            <Ic d={n.icon} size={20} /><span>{n.label}</span>
          </NavLink>
        ))}
      </nav>
      <section className="mc-glass mc-filters">
        <h2 className="section-label">Orbital layers</h2>
        {[["LEO", "≤ 2,000 km"], ["MEO", "2,000 – 20,000 km"], ["GEO", "≈ 35,786 km"]].map(([n, r], i) => (
          <label key={n} className="mc-check">
            <input type="checkbox" checked={mc.layers[i]} onChange={() => toggle(mc.layers, i)} />
            <i style={{ background: LAYER_HEX[i] }} /> {n} <small>({r})</small>
          </label>
        ))}
        <h2 className="section-label mt-3">Object type</h2>
        {["Active satellites", "Dead satellites", "Rocket bodies", "Debris", "Unknown", "High risk"].map((n, i) => (
          <button key={n} type="button" className={`mc-legend ${mc.kinds[i] ? "" : "off"}`} onClick={() => toggle(mc.kinds, i)} aria-pressed={mc.kinds[i]}>
            <i style={{ background: KIND_HEX[i], boxShadow: `0 0 8px ${KIND_HEX[i]}` }} /> {n}
          </button>
        ))}
        <p className="mc-hint">Click to show or hide on the globe; HEO objects are shown with MEO.</p>
      </section>
    </aside>
  );
}

// ------------------------------------------------------------------------------------------------ right: selected + alert

const KIND_LABEL = ["Active satellite", "Dead satellite", "Rocket body", "Debris", "Unknown object"];

function SelectedCard({ cat }: { cat: Catalogue }) {
  const sel = useMc(() => mc.selected);
  const follow = useMc(() => mc.follow);
  const [d, setD] = useState<LiveSatellite | null>(null);
  const [err, setErr] = useState(false);
  useEffect(() => {
    setD(null);
    setErr(false);
    if (sel === null) return;
    api.liveSatellite(sel).then(setD, () => setErr(true));
  }, [sel]);
  if (sel === null) {
    return (
      <section className="mc-glass mc-card">
        <h2 className="mc-card-title"><Ic d={I.target} size={18} /> Selected satellite</h2>
        <p className="mc-hint">Click any point on the globe to see its orbit and details.</p>
      </section>
    );
  }
  const idx = cat.index.get(sel);
  const kind = idx !== undefined ? cat.kinds[idx] : 4;
  const risky = mc.risky.has(sel);
  return (
    <section className="mc-glass mc-card">
      <div className="flex items-center justify-between">
        <h2 className="mc-card-title"><Ic d={I.target} size={18} /> Selected satellite</h2>
        <button type="button" className="mc-x" aria-label="Deselect" onClick={() => { mc.selected = null; mc.follow = false; emit(); }}><Ic d={I.x} size={16} /></button>
      </div>
      <div className="mc-sel-head">
        <span className="mc-sel-icon"><Ic d={I.sat} size={34} /></span>
        <span>
          <b>{d?.name ?? (idx !== undefined ? cat.names[idx] : `NORAD ${sel}`)}</b>
          <small>NORAD ID: {sel}</small>
        </span>
      </div>
      {err ? <p className="mc-hint">Details are unavailable for this object right now.</p> : (
        <dl className="mc-facts">
          <div><dt><Ic d={I.alt} size={15} /> Altitude</dt><dd>{d ? `${Math.round(d.state.alt_km).toLocaleString()} km` : "…"}</dd></div>
          <div><dt><Ic d={I.speed} size={15} /> Velocity</dt><dd>{d ? `${d.state.speed_km_s.toFixed(2)} km/s` : "…"}</dd></div>
          <div><dt><Ic d={I.inc} size={15} /> Inclination</dt><dd>{d ? `${d.orbit.inclination_deg.toFixed(1)}°` : "…"}</dd></div>
          <div><dt><Ic d={I.period} size={15} /> Orbital period</dt><dd>{d ? `${d.orbit.period_min.toFixed(1)} min` : "…"}</dd></div>
        </dl>
      )}
      <div className="flex flex-wrap gap-2">
        <span className="mc-chip" style={{ color: KIND_HEX[kind], borderColor: `${KIND_HEX[kind]}66` }}><i style={{ background: KIND_HEX[kind] }} />{KIND_LABEL[kind]}</span>
        {risky && <span className="mc-chip" style={{ color: "var(--red-alert)", borderColor: "rgba(255,59,92,.45)" }}><i style={{ background: "var(--red-alert)" }} />Manoeuvre-level approach</span>}
      </div>
      <div className="mc-btns">
        <button type="button" className={`mc-btn ${follow ? "on" : ""}`} onClick={() => { mc.follow = !mc.follow; emit(); }}><Ic d={I.target} size={16} />{follow ? "Following" : "Follow satellite"}</button>
        <button type="button" className="mc-btn" onClick={() => { mc.selected = null; mc.follow = false; emit(); }}><Ic d={I.x} size={16} />Deselect</button>
      </div>
      <Link to={`/satellite/${sel}`} className="mc-link">Open in Satellite Inspector <Ic d={I.arrow} size={14} /></Link>
    </section>
  );
}

const meanAlt = (o: LiveConjunction["orbit_1"]) => (o ? `${Math.round((o.perigee_km + o.apogee_km) / 2).toLocaleString()} km` : "—");

function useAlt(id: number | undefined, orbit: LiveConjunction["orbit_1"]) {
  const [alt, setAlt] = useState<string>(meanAlt(orbit));
  useEffect(() => {
    if (!id || orbit) return;
    let alive = true;
    api.liveSatellite(id).then((d) => alive && setAlt(`${Math.round(d.state.alt_km).toLocaleString()} km`), () => undefined);
    return () => { alive = false; };
  }, [id, orbit]);
  return alt;
}

function AlertCard({ c, pc, loading }: { c: LiveConjunction | null; pc: number; loading: boolean }) {
  const now = useNow(1000);
  const alt1 = useAlt(c?.norad_id_1, c?.orbit_1);
  const alt2 = useAlt(c?.norad_id_2, c?.orbit_2);
  if (loading) return <section className="mc-glass mc-card"><p className="mc-hint">Loading the 48 h collision screen…</p></section>;
  if (!c) {
    return (
      <section className="mc-glass mc-card mc-safe">
        <h2 className="mc-card-title" style={{ color: "var(--green)" }}>✓ No high-risk approaches in the next 48 h</h2>
        <p className="mc-hint">No close approach reaches the Manoeuvre level (Pc ≥ 1 in 10,000).</p>
      </section>
    );
  }
  const tca = Date.parse(c.tca_utc);
  return (
    <section className="mc-card alert-card">
      <h2 className="mc-card-title" style={{ color: "var(--red-alert)" }}><Ic d={I.alert} size={18} /> Collision alert</h2>
      <div className="mc-pair">
        <button type="button" onClick={() => { mc.selected = c.norad_id_1; emit(); }}><b>{c.name_1}</b><small>{alt1}</small></button>
        <span className="mc-chev" aria-hidden="true">›››</span>
        <button type="button" onClick={() => { mc.selected = c.norad_id_2; emit(); }}><b>{c.name_2}</b><small>{alt2}</small></button>
      </div>
      <dl className="mc-alert-nums">
        <div><dt>Closest approach</dt><dd>{metres(c.min_range_km)}</dd></div>
        <div><dt>Probability</dt><dd>{(pc * 100).toFixed(pc >= 0.001 ? 2 : 3)}%</dd></div>
      </dl>
      <p className="mc-tca"><span className="tabular">{ist(tca)}</span> · <b className="tabular">{countdown(tca - now)}</b></p>
      <div className="mc-btns">
        <PreviewButton spec={specFromConj(c, "MANOEUVRE", pc, reportUrl(c))} className="mc-btn mc-btn-alert" />
        <Link to={reportUrl(c)} className="mc-btn mc-btn-alert">View details <Ic d={I.arrow} size={14} /></Link>
      </div>
    </section>
  );
}

// ------------------------------------------------------------------------------------------------ bottom: data status, time control, mini-map

function DataStatus({ cat, updated }: { cat: Catalogue | null; updated: string | null }) {
  const fps = useMc(() => mc.fps);
  const low = useMc(() => mc.lowQuality);
  const age = cat ? (Date.now() - Date.parse(cat.fetched)) / 3.6e6 : null;
  return (
    <section className="mc-glass mc-status">
      <h2 className="section-label">Data status</h2>
      <dl>
        <div><dt>Objects tracked</dt><dd className="tabular">{cat ? cat.count.toLocaleString() : "…"}</dd></div>
        <div><dt>Elements fetched</dt><dd className="tabular">{age !== null ? `${age < 1 ? `${Math.round(age * 60)} min` : `${age.toFixed(1)} h`} ago` : "…"}</dd></div>
        <div><dt>Collision screen</dt><dd className="tabular">{updated ? ist(updated).replace(/^\d+ \w+ \d+, /, "") : "…"}</dd></div>
        <div><dt>Globe</dt><dd className="tabular">{fps || "…"} fps{low ? " · lite" : ""}</dd></div>
      </dl>
    </section>
  );
}

/** How the next 48 h of close approaches are classified: Manoeuvre / Review required / No manoeuvre. */
function Decisions({ buckets }: { buckets: { recommendation: string; count: number }[] | null }) {
  const n = (r: string) => (buckets ? (buckets.find((b) => b.recommendation === r)?.count ?? 0).toLocaleString() : "…");
  return (
    <section className="mc-glass mc-decide" aria-label="Recommendations for the next 48 hours">
      <span>Next 48 h<br />decisions</span>
      <Link to="/alerts" className="mc-dec man" title="Pc ≥ 1 in 10,000: plan an avoidance manoeuvre"><b>{n("MANOEUVRE")}</b><small>Manoeuvre</small></Link>
      <Link to="/alerts" className="mc-dec rev" title="1 in 1,000,000 ≤ Pc < 1 in 10,000: an analyst reviews"><b>{n("REVIEW REQUIRED")}</b><small>Review required</small></Link>
      <Link to="/alerts" className="mc-dec ok" title="Pc below 1 in 1,000,000: no action"><b>{n("NO-MANOEUVRE")}</b><small>No manoeuvre</small></Link>
    </section>
  );
}

/** Small corner toolbar: the globe always shows live time. */
function ViewTools() {
  const full = () => (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen()).catch(() => undefined);
  return (
    <div className="mc-tools">
      <button type="button" className="mc-btn" onClick={() => { mc.follow = false; mc.resetView++; emit(); }}><Ic d={I.cube} size={16} />3D view</button>
      <button type="button" className="mc-btn" onClick={full}><Ic d={I.full} size={16} />Fullscreen</button>
    </div>
  );
}

function MiniMap() {
  const sel = useMc(() => mc.selected);
  const ref = useRef<HTMLCanvasElement>(null);
  const [track, setTrack] = useState<{ lat: number[]; lon: number[] } | null>(null);
  useEffect(() => {
    setTrack(null);
    if (sel === null) return;
    api.liveSatellite(sel).then((d) => setTrack({ lat: d.track.lat_deg, lon: d.track.lon_deg }), () => undefined);
  }, [sel]);
  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const img = new Image();
    img.src = "/textures/earth_day_1k.jpg";
    const draw = () => {
      const g = cv.getContext("2d")!;
      const W = cv.width, H = cv.height;
      g.clearRect(0, 0, W, H);
      if (img.complete) { g.globalAlpha = 0.85; g.drawImage(img, 0, 0, W, H); g.globalAlpha = 1; }
      // night side
      const t = simNow();
      const d = new Date(t);
      const sunLon = -((d.getUTCHours() + d.getUTCMinutes() / 60) - 12) * 15;
      const x = (lon: number) => ((((lon + 180) % 360) + 360) % 360) / 360 * W;
      g.fillStyle = "rgba(2,6,15,0.55)";
      const nx = x(sunLon + 180);
      g.fillRect(nx - W / 4, 0, W / 2, H);
      if (nx - W / 4 < 0) g.fillRect(nx - W / 4 + W, 0, W / 2, H);
      if (nx + W / 4 > W) g.fillRect(nx + W / 4 - W - W / 2, 0, W / 2, H);
      if (track) {
        g.strokeStyle = "#22D3EE";
        g.lineWidth = 1.5;
        g.beginPath();
        track.lat.forEach((la, i) => {
          const px = x(track.lon[i]), py = (90 - la) / 180 * H;
          if (i === 0 || Math.abs(track.lon[i] - track.lon[i - 1]) > 180) g.moveTo(px, py); else g.lineTo(px, py);
        });
        g.stroke();
        g.fillStyle = "#fff";
        g.beginPath();
        g.arc(x(track.lon[0]), (90 - track.lat[0]) / 180 * H, 3.5, 0, Math.PI * 2);
        g.fill();
      }
      g.strokeStyle = "rgba(56,140,255,0.35)";
      g.strokeRect(0.5, 0.5, W - 1, H - 1);
    };
    img.onload = draw;
    draw();
    const h = setInterval(draw, 5000);
    return () => clearInterval(h);
  }, [track]);
  return (
    <section className="mc-glass mc-mini">
      <canvas ref={ref} width={300} height={150} aria-label="Overview map: day and night, and the selected object's ground track" />
      <small>{sel === null ? "Day/night now · select an object for its ground track" : "Ground track, next orbit"}</small>
    </section>
  );
}

// ------------------------------------------------------------------------------------------------ page

export default function Overview() {
  const [cat, setCat] = useState<Catalogue | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const { data } = useReport48(60_000);
  const loc = useLocation();
  const nav = useNavigate();

  useEffect(() => { catalogue().then(setCat, (e) => setErr(String(e?.message ?? e))); }, []);
  useEffect(() => { document.title = "ASTRAVEX · Mission control"; }, []);

  const man = data?.buckets.find((b) => b.recommendation === "MANOEUVRE");
  const urgent = useMemo(() => {
    if (!man) return null;
    const now = Date.now();
    let best: { c: LiveConjunction; pc: number } | null = null;
    man.items.forEach((c, i) => {
      const t = Date.parse(c.tca_utc);
      if (t > now && (!best || t < Date.parse(best.c.tca_utc))) best = { c, pc: c.pc_estimate ?? man.pc_estimates[i] ?? 0 };
    });
    return best as { c: LiveConjunction; pc: number } | null;
  }, [man]);

  useEffect(() => {
    if (!man) return;
    mc.risky = new Set(man.items.flatMap((c) => [c.norad_id_1, c.norad_id_2]));
    emit();
  }, [man]);

  // /overview?sat=ID selects that object
  useEffect(() => {
    const want = Number(new URLSearchParams(loc.search).get("sat"));
    if (want) { mc.selected = want; emit(); nav("/overview", { replace: true }); }
  }, [loc.search, nav]);

  const onPick = useCallback((id: number | null) => { mc.selected = id; if (id === null) mc.follow = false; emit(); }, []);

  return (
    <div className="mc-root">
      <div className="mc-globe">{cat ? <Globe cat={cat} onPick={onPick} /> : <p className="mc-hint mc-center">{err ? `Live data unavailable: ${err}` : "Loading every tracked object…"}</p>}</div>
      <TopBar cat={cat} high={man ? man.count : data ? 0 : null} />
      <Sidebar />
      <aside className="mc-right">
        {cat && <SelectedCard cat={cat} />}
        <AlertCard c={urgent?.c ?? null} pc={urgent?.pc ?? 0} loading={!data} />
      </aside>
      <footer className="mc-bottom">
        <DataStatus cat={cat} updated={data?.fetched_utc ?? null} />
        <div className="mc-mid">
          <Decisions buckets={data?.buckets ?? null} />
          <ViewTools />
        </div>
        <MiniMap />
      </footer>
    </div>
  );
}
