// ASTRAVEX landing page: a scroll-driven cinematic story over a live 3-D scene. The scene (three.js) loads lazily
// behind a loader; with reduced motion, or without WebGL, the same story is shown as a static page.
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import { Component, useCallback, useEffect, useMemo, useRef, useState, type ComponentType, type ReactNode } from "react";
import { useNavigate } from "react-router";
import { plainReasons } from "../lib/live";
import { loadSky, loadStory, pcFor, type Sky, type Story } from "./data";
import "./landing.css";
import { CHAPTERS, setQuality, story } from "./store";

gsap.registerPlugin(ScrollTrigger);

type SceneModule = { default: ComponentType<{ sky: Sky; st: Story; onSlow: () => void }>; preload: (low: boolean, f: (x: number) => void) => Promise<void> };

const reducedMotion = () => window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
function webglOk(): boolean {
  try {
    const c = document.createElement("canvas");
    return !!(c.getContext("webgl2") || c.getContext("webgl"));
  } catch {
    return false;
  }
}
const weakDevice = () => (navigator.hardwareConcurrency ?? 8) <= 4 || ((navigator as unknown as { deviceMemory?: number }).deviceMemory ?? 8) <= 4;

class SceneBoundary extends Component<{ fallback: ReactNode; children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  render() {
    return this.state.failed ? this.props.fallback : this.props.children;
  }
}

const fmt = (n: number) => n.toLocaleString("en-US");
const oneIn = (pc: number) => (pc > 0 ? `1 in ${fmt(Math.round(1 / pc))}` : "—");
function hms(ms: number) {
  const s = Math.max(0, Math.floor(ms / 1000));
  return `${String(Math.floor(s / 3600)).padStart(2, "0")}:${String(Math.floor((s % 3600) / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}
const missText = (km: number) => (km < 1 ? `${Math.round(km * 1000)} m` : `${km.toFixed(2)} km`);

// ------------------------------------------------------------------------------------------------ small pieces

function Typewriter({ text, speed = 28, start = true, className }: { text: string; speed?: number; start?: boolean; className?: string }) {
  const [n, setN] = useState(0);
  useEffect(() => {
    if (!start) return setN(0);
    let i = 0;
    const t = window.setInterval(() => {
      i++;
      setN(i);
      if (i >= text.length) window.clearInterval(t);
    }, speed);
    return () => window.clearInterval(t);
  }, [text, speed, start]);
  return <span className={className}>{text.slice(0, n)}<span className="caret" aria-hidden="true">{n < text.length ? "▌" : ""}</span></span>;
}

function Loader({ progress, status, done }: { progress: number; status: string; done: boolean }) {
  return (
    <div className={`lp-loader ${done ? "is-done" : ""}`} role="status" aria-live="polite">
      <div className="radar" aria-hidden="true"><div className="sweep" /><i /><i /><i /></div>
      <p className="lp-mono lp-loader-title"><Typewriter text="INITIALIZING ORBITAL SCAN…" speed={45} /></p>
      <div className="lp-bar"><div style={{ width: `${Math.round(progress * 100)}%` }} /></div>
      <p className="lp-mono lp-loader-status">{status} · {Math.round(progress * 100)}%</p>
    </div>
  );
}

function useCount(target: number, active: boolean, decimals = 0) {
  const [v, setV] = useState(0);
  useEffect(() => {
    if (!active) return;
    const o = { x: 0 };
    const tw = gsap.to(o, { x: target, duration: 1.8, ease: "power3.out", onUpdate: () => setV(o.x) });
    return () => void tw.kill();
  }, [target, active]);
  return v.toFixed(decimals);
}

function Ambient({ on }: { on: boolean }) {
  const ctx = useRef<AudioContext | null>(null);
  useEffect(() => {
    if (!on) {
      void ctx.current?.close();
      ctx.current = null;
      return;
    }
    const ac = new AudioContext();
    ctx.current = ac;
    const out = ac.createGain();
    out.gain.value = 0;
    out.gain.linearRampToValueAtTime(0.07, ac.currentTime + 2);
    const lp = ac.createBiquadFilter();
    lp.type = "lowpass";
    lp.frequency.value = 420;
    lp.connect(out).connect(ac.destination);
    [55, 82.4, 110.3].forEach((f, i) => {
      const o = ac.createOscillator();
      o.type = i === 1 ? "triangle" : "sine";
      o.frequency.value = f;
      o.detune.value = i * 4;
      const lfo = ac.createOscillator(), lg = ac.createGain();
      lfo.frequency.value = 0.05 + i * 0.03;
      lg.gain.value = 3;
      lfo.connect(lg).connect(o.detune);
      o.connect(lp);
      o.start();
      lfo.start();
    });
    return () => void ac.close();
  }, [on]);
  return null;
}

function Warp({ active }: { active: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    if (!active || !ref.current) return;
    const c = ref.current, g = c.getContext("2d")!;
    c.width = innerWidth;
    c.height = innerHeight;
    const stars = Array.from({ length: 700 }, () => ({ a: Math.random() * Math.PI * 2, r: Math.random() * 40, v: 0.6 + Math.random() * 2.4 }));
    let raf = 0;
    const t0 = performance.now();
    const draw = (t: number) => {
      const k = Math.min(1, (t - t0) / 1100);
      g.fillStyle = `rgba(2,3,10,${0.35 - k * 0.2})`;
      g.fillRect(0, 0, c.width, c.height);
      const cx = c.width / 2, cy = c.height / 2;
      g.lineCap = "round";
      for (const s of stars) {
        const r0 = s.r * (1 + k * 30 * s.v), r1 = r0 * (1 + 0.25 + k * 1.4);
        g.strokeStyle = `rgba(${170 + s.v * 30},${210},255,${0.25 + k * 0.7})`;
        g.lineWidth = 0.6 + k * 2 * s.v;
        g.beginPath();
        g.moveTo(cx + Math.cos(s.a) * r0, cy + Math.sin(s.a) * r0);
        g.lineTo(cx + Math.cos(s.a) * r1, cy + Math.sin(s.a) * r1);
        g.stroke();
      }
      if (k > 0.8) {
        g.fillStyle = `rgba(220,235,255,${(k - 0.8) * 5})`;
        g.fillRect(0, 0, c.width, c.height);
      }
      if (k < 1) raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [active]);
  return <canvas ref={ref} className={`lp-warp ${active ? "on" : ""}`} aria-hidden="true" />;
}

// ------------------------------------------------------------------------------------------------ the story (HUD)

function Chapters({ st, sky, active, onLaunch, staticMode }: { st: Story | null; sky: Sky | null; active: number; onLaunch: () => void; staticMode: boolean }) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const t = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(t);
  }, []);
  const pair = st?.pair;
  const tca = pair ? Date.parse(pair.tca_utc) : 0;
  const reasons = useMemo(() => plainReasons(pair?.ai_reasons), [pair]);
  const pcLo = pair ? Math.min(pcFor(pair.min_range_km, 0.5), pcFor(pair.min_range_km, 2)) : 0;
  const pcHi = pair ? Math.max(pcFor(pair.min_range_km, 0.5), pcFor(pair.min_range_km, 2)) : 0;
  const riskPct = st ? Math.min(100, Math.max(4, ((Math.log10(st.pairPc) + 8) / 6) * 100)) : 0;
  const objects = sky?.count ?? 30994;
  const seen = (i: number) => staticMode || active >= i;
  const caught = useCount(st?.caught ?? 0, seen(5));
  const esa = useCount(st?.esaCaught ?? 0, seen(5));
  const review = useCount((st?.reviewRate ?? 0) * 100, seen(5));
  const falseM = useCount(st?.falseManoeuvres ?? 0, seen(5));
  const objCount = useCount(objects, seen(2));
  const close = useCount(st?.total48 ?? 0, seen(2));

  return (
    <div className="lp-chapters">
      <section className="lp-ch ch-1" data-ch={0}>
        <div className="hud center">
          <h1 className="lp-title" data-text="ASTRAVEX">ASTRAVEX</h1>
          <p className="lp-tag">Predicting satellite collisions before they happen.</p>
          {!staticMode && <p className="lp-scroll">Scroll to begin the mission <span>↓</span></p>}
        </div>
      </section>

      <section className="lp-ch ch-2" data-ch={1}>
        <div className="hud left">
          <p className="lp-kicker">Chapter 2 · Earth</p>
          <h2>Earth's orbit is getting crowded.</h2>
          <p className="lp-sub">Night falls over the cities while the Sun rises behind the limb.</p>
        </div>
      </section>

      <section className="lp-ch ch-3" data-ch={2}>
        <div className="hud left">
          <p className="lp-kicker">Chapter 3 · The debris cloud</p>
          <h2><span className="lp-num">{fmt(Number(objCount))}</span> objects tracked</h2>
          <p className="lp-big"><span className="lp-num">{fmt(Number(close))}</span> close approaches in the next {st?.hours ?? 48} h</p>
          <ul className="lp-legend">
            <li><i style={{ background: "#4d9eff" }} />Active satellites</li>
            <li><i style={{ background: "#9ea8bd" }} />Dead satellites</li>
            <li><i style={{ background: "#ff9433" }} />Rocket bodies</li>
            <li><i style={{ background: "#a78bfa" }} />Debris</li>
          </ul>
          <p className="lp-src">{sky ? (sky.live ? "Live positions from Space-Track, propagated with SGP4" : "Cached snapshot (live data unavailable)") : ""}</p>
        </div>
      </section>

      <section className="lp-ch ch-4" data-ch={3}>
        <div className="hud left danger">
          <p className="lp-alert">⚠ COLLISION RISK DETECTED</p>
          {pair && (
            <>
              <h2>{pair.name_1} <span className="x">×</span> {pair.name_2}</h2>
              <p className="lp-mono lp-count">CLOSEST APPROACH IN {hms(tca - now)} · MISS {missText(pair.min_range_km)}</p>
              <p className="lp-sub">{fmt(Math.round(pair.relative_speed_km_s * 3600))} km/h relative speed · {new Date(tca).toISOString().slice(0, 16).replace("T", " ")} UTC · a real Manoeuvre-level pair from the next 48 h (models not to scale)</p>
            </>
          )}
        </div>
      </section>

      <section className="lp-ch ch-5" data-ch={4}>
        <div className="hud right">
          {pair && st && (
            <div className={`holo ${seen(4) ? "on" : ""}`}>
              <p className="lp-kicker">ASTRAVEX analysis</p>
              <div className="risk"><span>Collision risk</span><b>{oneIn(st.pairPc)}</b></div>
              <div className="riskbar"><div style={{ width: seen(4) ? `${riskPct}%` : 0 }} /><em style={{ left: `${Math.min(98, Math.max(2, ((Math.log10(pcLo) + 8) / 6) * 100))}%`, right: `${100 - Math.min(98, ((Math.log10(pcHi) + 8) / 6) * 100)}%` }} /></div>
              <p className="lp-small">Range if the position uncertainty is ½× to 2×: {oneIn(pcHi)} – {oneIn(pcLo)}</p>
              <p className="lp-kicker mt">Why</p>
              <ol className="why">{reasons.map((r, i) => <li key={r}><Typewriter text={r} start={seen(4)} speed={22 + i * 8} /></li>)}</ol>
              <div className={`stamp ${seen(4) ? "on" : ""}`}>MANOEUVRE</div>
              <p className={`avoided ${active >= 4 || staticMode ? "on" : ""}`}>✓ Collision avoided: a small burn lifts one orbit.</p>
            </div>
          )}
        </div>
      </section>

      <section className="lp-ch ch-6" data-ch={5}>
        <div className="hud center wide">
          <p className="lp-kicker">Results on ESA's real warnings (2015–2019)</p>
          <div className="glass-grid">
            <div className="glass"><b>{caught} of {st?.dangerous ?? "…"}</b><span>dangerous events caught</span><small>ESA rule: {esa}</small></div>
            <div className="glass"><b>{Math.round(Number(review))}%</b><span>of events sent to a human</span></div>
            <div className="glass"><b>{falseM}</b><span>false manoeuvres</span></div>
            <div className="glass"><b>{st?.hours ?? 48} h</b><span>early warning</span></div>
          </div>
        </div>
      </section>

      <section className="lp-ch ch-7" data-ch={6}>
        <div className="hud center top">
          <p className="lp-kicker">How it works</p>
          <h2>TRACK → PREDICT → ALERT</h2>
          {staticMode && (
            <div className="glass-grid three">
              <div className="glass"><b>Track</b><span>Every tracked object, propagated with SGP4 from live Space-Track data.</span></div>
              <div className="glass"><b>Predict</b><span>LightGBM forecasts the risk 2 days ahead, with a 90% range and reasons.</span></div>
              <div className="glass"><b>Alert</b><span>Manoeuvre-level approaches reach the dashboard and Telegram.</span></div>
            </div>
          )}
        </div>
      </section>

      <section className="lp-ch ch-8" data-ch={7}>
        <div className="hud center">
          <button type="button" className="launch" onClick={onLaunch}>LAUNCH MISSION CONTROL →</button>
          <p className="lp-src">Imagery: NASA Blue Marble &amp; Black Marble (GIBS) · land mask © OpenStreetMap contributors</p>
        </div>
      </section>
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ page

export default function Landing() {
  const navigate = useNavigate();
  const staticMode = useMemo(() => reducedMotion() || !webglOk(), []);
  const [Scene, setScene] = useState<SceneModule["default"] | null>(null);
  const [sky, setSky] = useState<Sky | null>(null);
  const [st, setSt] = useState<Story | null>(null);
  const [progress, setProgress] = useState(0);
  const [status, setStatus] = useState("Loading the scene");
  const [ready, setReady] = useState(false);
  const [sceneFailed, setSceneFailed] = useState(false);
  const [active, setActive] = useState(0);
  const [sound, setSound] = useState(false);
  const [warp, setWarp] = useState(false);
  const [flash, setFlash] = useState(false);
  const cursor = useRef<HTMLDivElement>(null);
  const root = useRef<HTMLDivElement>(null);

  // load: the scene module + textures, our live data, the story numbers (each a share of the progress bar)
  useEffect(() => {
    let alive = true;
    const parts = { scene: 0, tex: 0, sky: 0, story: 0 };
    const bump = () => alive && setProgress(parts.scene * 0.15 + parts.tex * 0.35 + parts.sky * 0.35 + parts.story * 0.15);
    const t0 = performance.now();
    const low = weakDevice();
    if (low) setQuality("low");
    const skyP = loadSky().then((s) => { parts.sky = 1; bump(); if (alive) { setSky(s); setStatus(`${fmt(s.count)} tracked objects received`); } return s; });
    const storyP = loadStory().then((s) => { parts.story = 1; bump(); if (alive) setSt(s); return s; });
    const sceneP = staticMode ? Promise.resolve(null) : import("./Scene").then(async (m: SceneModule) => {
      parts.scene = 1;
      bump();
      if (alive) setStatus("Loading NASA Earth imagery");
      await m.preload(low, (f) => { parts.tex = f; bump(); });
      return m;
    });
    Promise.all([sceneP, skyP, storyP])
      .then(([m]) => {
        if (!alive) return;
        if (m) setScene(() => m.default);
        setStatus("Scan complete");
        window.setTimeout(() => alive && setReady(true), Math.max(300, 1600 - (performance.now() - t0)));
      })
      .catch(() => alive && (setSceneFailed(true), setReady(true)));
    return () => {
      alive = false;
    };
  }, [staticMode]);

  // scroll → story progress; mouse → parallax + reticle
  useEffect(() => {
    const onScroll = () => {
      story.progress = Math.min(CHAPTERS.length - 1, window.scrollY / window.innerHeight);
      const a = Math.round(story.progress);
      setActive((p) => (p === a ? p : a));
    };
    const onMove = (e: MouseEvent) => {
      story.mouseX = (e.clientX / innerWidth) * 2 - 1;
      story.mouseY = (e.clientY / innerHeight) * 2 - 1;
      if (cursor.current) cursor.current.style.transform = `translate(${e.clientX}px, ${e.clientY}px)`;
    };
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("mousemove", onMove, { passive: true });
    return () => {
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("mousemove", onMove);
    };
  }, []);

  // reset scroll on arrival, hide the page scrollbar flash, and HUD fade-ins synced to each chapter
  useEffect(() => {
    window.scrollTo(0, 0);
    if (!ready || staticMode) return;
    const ctx = gsap.context(() => {
      gsap.utils.toArray<HTMLElement>(".lp-ch .hud").forEach((el) => {
        gsap.fromTo(el, { autoAlpha: 0, y: 50, filter: "blur(6px)" }, {
          autoAlpha: 1, y: 0, filter: "blur(0px)", duration: 0.9, ease: "power3.out",
          scrollTrigger: { trigger: el.parentElement!, start: "top 55%", end: "bottom 45%", toggleActions: "play reverse play reverse" },
        });
      });
      ScrollTrigger.create({ trigger: ".ch-4", start: "top 50%", onEnter: () => { setFlash(true); window.setTimeout(() => setFlash(false), 1400); } });
    }, root);
    return () => ctx.revert();
  }, [ready, staticMode]);

  const onSlow = useCallback(() => setQuality("low"), []);
  const launch = () => {
    if (staticMode) return navigate("/overview");
    setWarp(true);
    window.setTimeout(() => navigate("/overview"), 1150);
  };
  const goto = (i: number) => window.scrollTo({ top: i * innerHeight, behavior: staticMode ? "auto" : "smooth" });

  const showStatic = staticMode || sceneFailed;
  return (
    <div ref={root} className={`landing ${showStatic ? "is-static" : ""}`}>
      {showStatic ? (
        <div className="lp-static-bg" aria-hidden="true"><div className="lp-static-globe" /></div>
      ) : (
        <div className="lp-canvas" aria-hidden="true">
          {Scene && sky && st && (
            <SceneBoundary fallback={<div className="lp-static-bg"><div className="lp-static-globe" /></div>}>
              <Scene sky={sky} st={st} onSlow={onSlow} />
            </SceneBoundary>
          )}
        </div>
      )}

      <header className="lp-top">
        <a href="/" className="lp-logo" onClick={(e) => { e.preventDefault(); goto(0); }}><span className="dot" />ASTRAVEX</a>
        <nav className="lp-dots" aria-label="Chapters">
          {CHAPTERS.map((c, i) => (
            <button key={c} type="button" title={c} aria-label={`Chapter ${i + 1}: ${c}`} aria-current={active === i} className={active === i ? "on" : ""} onClick={() => goto(i)} />
          ))}
        </nav>
        <div className="lp-actions">
          {!showStatic && (
            <button type="button" className="lp-sound" onClick={() => setSound((s) => !s)} aria-pressed={sound} title={sound ? "Mute ambient sound" : "Play ambient sound"}>
              {sound ? "🔊" : "🔇"}
            </button>
          )}
          <button type="button" className="lp-skip" onClick={() => navigate("/overview")}>Skip to mission control →</button>
        </div>
      </header>

      <Chapters st={st} sky={sky} active={active} onLaunch={launch} staticMode={showStatic} />

      {!showStatic && <Loader progress={progress} status={status} done={ready} />}
      <div className={`lp-flash ${flash ? "on" : ""}`} aria-hidden="true" />
      {!showStatic && <div ref={cursor} className="lp-cursor" aria-hidden="true" />}
      <Ambient on={sound} />
      <Warp active={warp} />
    </div>
  );
}
