// Animated close-up of one conjunction: both objects fly along their TCA velocity vectors (straight lines are an
// excellent approximation within a couple of minutes of TCA), the camera zooms from hundreds of km down to the
// miss distance, and the verdict follows the screening result: collision if the miss distance is inside the
// combined hard-body radius, otherwise a pass-by graded by the indicative Pc.
import { useEffect, useMemo, useRef, useState } from "react";
import type { Approach, ConjunctionResponse } from "../api";
import { fmtNum, fmtProb } from "../lib/format";
import { cssVar } from "../lib/theme";
import { RegimeBadge } from "./OrbitRegime";
import { primaryButton, secondaryButton } from "./ui";

type V3 = [number, number, number];
const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a: V3, k: number): V3 => [a[0] * k, a[1] * k, a[2] * k];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a: V3) => Math.hypot(a[0], a[1], a[2]);
const unit = (a: V3): V3 => mul(a, 1 / (norm(a) || 1));
const rotAbout = (v: V3, k: V3, ang: number): V3 => {
  // Rodrigues
  const c = Math.cos(ang), s = Math.sin(ang);
  return add(add(mul(v, c), mul(cross(k, v), s)), mul(k, dot(k, v) * (1 - c)));
};

const fmtLen = (km: number) => (km < 1 ? `${fmtNum(km * 1000, km < 0.01 ? 2 : km < 0.1 ? 1 : 0)} m` : `${fmtNum(km, km < 10 ? 2 : km < 100 ? 1 : 0)} km`);
const niceStep = (x: number) => {
  const p = Math.pow(10, Math.floor(Math.log10(x)));
  const m = x / p;
  return (m >= 5 ? 5 : m >= 2 ? 2 : 1) * p;
};

export type Verdict = { key: "collision" | "high" | "elevated" | "safe"; title: string; color: string; detail: string };

export function verdictFor(a: Approach, hbrKm: number): Verdict {
  const pc = a.pc_assumed_covariance;
  if (a.miss_distance_km <= hbrKm)
    return { key: "collision", title: "Collision predicted", color: "var(--status-critical)", detail: `The predicted miss distance is inside the combined hard-body radius (${fmtLen(hbrKm)}): on these orbits the objects hit.` };
  if (pc !== null && pc >= 1e-4)
    return { key: "high", title: "High risk: collision possible", color: "var(--status-critical)", detail: "The objects pass, but the position uncertainty makes a hit plausible (Pc ≥ 1 in 10,000, a common manoeuvre threshold)." };
  if (pc !== null && pc >= 1e-6)
    return { key: "elevated", title: "Close pass: elevated risk", color: "var(--status-warning)", detail: "The objects pass with a small but non-negligible probability of collision (Pc between 1 in a million and 1 in 10,000)." };
  return { key: "safe", title: "Safe pass-by", color: "var(--status-good)", detail: "The objects pass each other with a negligible probability of collision." };
}

interface Scene {
  a0: V3; b0: V3; va: V3; vb: V3; // positions relative to the TCA midpoint, km; velocities km/s
  miss: number; hbr: number; sigma: number; span: number; collide: boolean;
  ex: V3; ey: V3; n: V3; // encounter-plane basis
}

function buildScene(a: Approach, res: ConjunctionResponse): Scene | null {
  if (!a.teme_a || !a.teme_b) return null;
  const ra = a.teme_a.r_km as V3, rb = a.teme_b.r_km as V3;
  const va = a.teme_a.v_km_s as V3, vb = a.teme_b.v_km_s as V3;
  const mid = mul(add(ra, rb), 0.5);
  const a0 = sub(ra, mid), b0 = sub(rb, mid);
  let n = cross(va, vb);
  if (norm(n) < 1e-6 * norm(va) * norm(vb)) n = cross(sub(rb, ra), va);
  if (norm(n) < 1e-12) n = cross(va, [0, 0, 1]);
  n = unit(n);
  let ex = add(unit(va), unit(vb));
  if (norm(ex) < 0.2) ex = unit(va); // nearly head-on
  ex = unit(sub(ex, mul(n, dot(ex, n))));
  const ey = cross(n, ex);
  const hbr = res.assumptions.hard_body_radius_km;
  const [sr, st, sn] = res.assumptions.sigma_rtn_km;
  const rel = norm(sub(va, vb));
  // show the last ~600 km of relative approach, at least 20 s and at most 3 min
  const span = Math.min(180, Math.max(20, 600 / Math.max(rel, 0.05)));
  return { a0, b0, va, vb, miss: a.miss_distance_km, hbr, sigma: Math.hypot(sr, st, sn), span, collide: a.miss_distance_km <= hbr, ex, ey, n };
}

const DURATION_MS = 11000; // one full pass, with slow motion around TCA
const progressToTime = (u: number, span: number) => span * Math.sign(u) * Math.pow(Math.abs(u), 2.4);

export function EncounterView({ res, names, colours }: { res: ConjunctionResponse; names: string[]; colours: string[] }) {
  const [idx, setIdx] = useState(0);
  const approach = res.approaches[idx];
  const scene = useMemo(() => (approach ? buildScene(approach, res) : null), [approach, res]);
  const verdict = approach ? verdictFor(approach, res.assumptions.hard_body_radius_km) : null;
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const reduced = typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const [playing, setPlaying] = useState(!reduced);
  const [u, setU] = useState(reduced ? 0 : -1); // progress -1..1, 0 = TCA
  const uRef = useRef(u);
  uRef.current = u;

  useEffect(() => {
    setU(reduced ? 0 : -1);
    setPlaying(!reduced);
  }, [idx, res, reduced]);

  // playback clock
  useEffect(() => {
    if (!playing) return;
    let raf = 0;
    let prev = performance.now();
    const tick = (now: number) => {
      const next = Math.min(1, uRef.current + ((now - prev) / DURATION_MS) * 2);
      prev = now;
      setU(next);
      if (next >= 1) setPlaying(false);
      else raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing]);

  // drawing
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !scene) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = canvas.clientWidth, H = canvas.clientHeight;
    if (canvas.width !== Math.round(W * dpr)) {
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    const t = progressToTime(u, scene.span);
    const pa = add(scene.a0, mul(scene.va, t));
    const pb = add(scene.b0, mul(scene.vb, t));
    const sep = norm(sub(pb, pa));

    // camera: oblique view of the encounter plane, gently swinging for depth
    const az = 0.35 * Math.sin(u * 1.3) + 0.15;
    const tilt = 0.55; // radians away from looking straight down on the plane
    const sx = rotAbout(scene.ex, scene.n, az);
    const sy0 = cross(scene.n, sx);
    const sy = add(mul(sy0, Math.cos(tilt)), mul(scene.n, Math.sin(tilt)));
    const proj = (p: V3) => [dot(p, sx), dot(p, sy)] as const;

    const impact = scene.collide && t >= 0;
    // follow camera: centred between the two objects, zoomed on their separation (ends on the miss distance);
    // after an impact it stays on the contact point
    const centre: V3 = impact ? [0, 0, 0] : mul(add(pa, pb), 0.5);
    const extent = impact ? Math.max(scene.miss * 1.6, scene.hbr * 5, 0.005) : Math.max(sep * 0.8, scene.miss * 1.6, scene.hbr * 5, 0.005);
    const scale = (Math.min(W, H) * 0.5) / extent;
    const cx = W / 2, cy = H / 2;
    const toScreen = (p: V3) => {
      const [x, y] = proj(sub(p, centre));
      return [cx + x * scale, cy - y * scale] as const;
    };

    const ink = cssVar("--ink"), ink2 = cssVar("--ink-2"), grid = cssVar("--grid");
    const cA = cssVar(colours[0].replace(/var\((--[^)]+)\)/, "$1")) || "#4f8fff";
    const cB = cssVar(colours[1].replace(/var\((--[^)]+)\)/, "$1")) || "#ff8a3d";

    // encounter-plane grid, perspective-free (orthographic) but tilted
    const step = niceStep(extent / 3);
    ctx.lineWidth = 1;
    ctx.strokeStyle = grid;
    ctx.globalAlpha = 0.7;
    const gN = Math.ceil((extent * 1.6) / step);
    for (let i = -gN; i <= gN; i++) {
      for (const [dir, other] of [[scene.ex, scene.ey], [scene.ey, scene.ex]] as const) {
        // grid fixed in space (it slides past the moving camera), snapped around the camera centre
        const oO = Math.round(dot(centre, other) / step), oD = Math.round(dot(centre, dir) / step);
        const p1 = add(mul(other, (i + oO) * step), mul(dir, (oD - gN) * step));
        const p2 = add(mul(other, (i + oO) * step), mul(dir, (oD + gN) * step));
        const [x1, y1] = toScreen(p1), [x2, y2] = toScreen(p2);
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;

    // uncertainty clouds and the hard-body sphere
    const cloud = (p: V3, col: string) => {
      const [x, y] = toScreen(p);
      const r = Math.max(scene.sigma * scale, 4);
      if (r > W * 3) return;
      const g = ctx.createRadialGradient(x, y, 0, x, y, r);
      g.addColorStop(0, col + "55");
      g.addColorStop(1, col + "00");
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fill();
    };
    const hexA = /^#/.test(cA) ? cA.slice(0, 7) : "#4f8fff";
    const hexB = /^#/.test(cB) ? cB.slice(0, 7) : "#ff8a3d";
    cloud(pa, hexA);
    cloud(pb, hexB);

    // paths: travelled (solid) and ahead (dashed)
    const path = (p0: V3, v: V3, col: string) => {
      const s = toScreen(add(p0, mul(v, -scene.span)));
      const now = toScreen(add(p0, mul(v, impact ? 0 : t)));
      const end = toScreen(add(p0, mul(v, scene.span)));
      const grad = ctx.createLinearGradient(s[0], s[1], now[0], now[1]);
      grad.addColorStop(0, col + "00");
      grad.addColorStop(1, col + "ff");
      ctx.strokeStyle = grad;
      ctx.lineWidth = 2.2;
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(s[0], s[1]);
      ctx.lineTo(now[0], now[1]);
      ctx.stroke();
      if (!impact) {
        ctx.strokeStyle = col + "66";
        ctx.lineWidth = 1.2;
        ctx.setLineDash([4, 6]);
        ctx.beginPath();
        ctx.moveTo(now[0], now[1]);
        ctx.lineTo(end[0], end[1]);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    };
    path(scene.a0, scene.va, hexA);
    path(scene.b0, scene.vb, hexB);

    // hard-body sphere around A, visible once zoomed in
    const hbrPx = scene.hbr * scale;
    if (hbrPx > 2) {
      const [x, y] = toScreen(impact ? scene.a0 : pa);
      ctx.strokeStyle = ink2;
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(x, y, hbrPx, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // miss-distance marker near TCA
    const nearTca = Math.abs(u) < 0.35;
    if (nearTca && !impact) {
      const [x1, y1] = toScreen(pa), [x2, y2] = toScreen(pb);
      ctx.strokeStyle = ink;
      ctx.globalAlpha = 1 - Math.abs(u) / 0.35;
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.font = "600 12px Inter, 'Segoe UI', system-ui, sans-serif";
      ctx.fillStyle = ink;
      const label = `${u <= 0.02 && u >= -0.02 ? "miss" : "separation"} ${fmtLen(sep)}`;
      ctx.textAlign = "right";
      ctx.fillText(label, Math.min(x1, x2) - 22, (y1 + y2) / 2 + 4);
      ctx.textAlign = "left";
      ctx.globalAlpha = 1;
    }

    // the objects
    const body = (p: V3, col: string, label: string, v: V3, below: boolean) => {
      const [x, y] = toScreen(p);
      const g = ctx.createRadialGradient(x, y, 0, x, y, 16);
      g.addColorStop(0, col + "cc");
      g.addColorStop(1, col + "00");
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(x, y, 16, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(x, y, 3.2, 0, Math.PI * 2);
      ctx.fill();
      // velocity arrow
      const [vx, vy] = proj(v);
      const vl = Math.hypot(vx, vy) || 1;
      const ax = x + (vx / vl) * 26, ay = y - (vy / vl) * 26;
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(ax, ay);
      ctx.stroke();
      const ang = Math.atan2(ay - y, ax - x);
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(ax - 7 * Math.cos(ang - 0.45), ay - 7 * Math.sin(ang - 0.45));
      ctx.lineTo(ax - 7 * Math.cos(ang + 0.45), ay - 7 * Math.sin(ang + 0.45));
      ctx.closePath();
      ctx.fill();
      ctx.font = "600 12px Inter, 'Segoe UI', system-ui, sans-serif";
      ctx.fillStyle = ink;
      ctx.fillText(label, x + 12, below ? y + 18 : y - 10);
    };

    if (!impact) {
      // labels on opposite sides so they never overlap when the objects are close
      const above = proj(sub(pb, pa))[1] >= 0;
      body(pa, hexA, names[0], scene.va, above);
      body(pb, hexB, names[1], scene.vb, !above);
    } else {
      // impact: flash, shock ring and a debris cloud expanding from the contact point
      const [x, y] = toScreen(scene.a0);
      const k = Math.min(1, t / (scene.span * 0.6));
      const flash = Math.max(0, 1 - k * 3);
      if (flash > 0) {
        const g = ctx.createRadialGradient(x, y, 0, x, y, 120);
        g.addColorStop(0, `rgba(255,255,240,${flash})`);
        g.addColorStop(0.3, `rgba(255,190,90,${flash * 0.6})`);
        g.addColorStop(1, "rgba(255,120,40,0)");
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(x, y, 120, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.strokeStyle = `rgba(255,200,120,${1 - k})`;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(x, y, 10 + k * Math.min(W, H) * 0.45, 0, Math.PI * 2);
      ctx.stroke();
      let seed = 7;
      const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
      for (let i = 0; i < 90; i++) {
        const ang = rnd() * Math.PI * 2;
        const sp = (0.15 + rnd()) * Math.min(W, H) * 0.42;
        const drift = i % 2 ? scene.va : scene.vb;
        const [dx, dy] = proj(unit(drift));
        const px = x + Math.cos(ang) * sp * k + dx * k * 60, py = y + Math.sin(ang) * sp * k - dy * k * 60;
        ctx.fillStyle = i % 2 ? hexA : hexB;
        ctx.globalAlpha = Math.max(0, 1 - k * 0.8);
        ctx.fillRect(px, py, 2, 2);
      }
      ctx.globalAlpha = 1;
    }

    // scale bar
    const bar = niceStep(extent / 2.5);
    const bpx = bar * scale;
    ctx.strokeStyle = ink2;
    ctx.fillStyle = ink2;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(16, H - 18);
    ctx.lineTo(16 + bpx, H - 18);
    ctx.moveTo(16, H - 23);
    ctx.lineTo(16, H - 13);
    ctx.moveTo(16 + bpx, H - 23);
    ctx.lineTo(16 + bpx, H - 13);
    ctx.stroke();
    ctx.font = "11px Inter, 'Segoe UI', system-ui, sans-serif";
    ctx.fillText(fmtLen(bar), 16, H - 28);

    // clock
    ctx.font = "600 13px Inter, 'Segoe UI', system-ui, sans-serif";
    ctx.fillStyle = ink;
    const sign = t < 0 ? "−" : "+";
    ctx.fillText(`TCA ${sign}${fmtNum(Math.abs(t), Math.abs(t) < 10 ? 2 : 1)} s`, W - 130, 26);
    ctx.font = "11px Inter, 'Segoe UI', system-ui, sans-serif";
    ctx.fillStyle = ink2;
    ctx.fillText(Math.abs(u) < 0.5 ? "slow motion" : "", W - 130, 42);
    ctx.fillText(`separation ${fmtLen(impact ? 0 : sep)}`, W - 130, H - 14);
  }, [u, scene, names, colours]);

  if (!approach) return null;
  return (
    <section id="encounter" className="panel p-5 sm:p-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold">Encounter view</h2>
          <p className="mt-0.5 text-sm text-ink-2">
            The two objects around their closest approach, in the plane of their crossing. The camera zooms in as they meet; motion slows near TCA.
          </p>
          <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs">
            {res.objects.map((o, i) => (
              <span key={i} className="inline-flex items-center gap-1.5">
                <span className="inline-block size-2 rounded-full" style={{ background: colours[i] }} aria-hidden="true" />
                <span className="font-medium">{names[i]}</span>
                <RegimeBadge orbit={o.orbit} />
              </span>
            ))}
          </div>
        </div>
        {res.approaches.length > 1 && (
          <div className="segmented flex text-xs" role="group" aria-label="Closest approach to show">
            {res.approaches.map((_, i) => (
              <button key={i} type="button" aria-pressed={idx === i} onClick={() => setIdx(i)} className={`px-3 py-1 ${idx === i ? "font-medium text-ink" : "text-ink-2 hover:text-ink"}`}>
                TCA {i + 1}
              </button>
            ))}
          </div>
        )}
      </div>

      {verdict && (
        <div
          className="mt-4 flex flex-wrap items-center gap-x-4 gap-y-2 rounded-xl px-4 py-3"
          style={{ background: `color-mix(in srgb, ${verdict.color} 14%, transparent)`, border: `1px solid color-mix(in srgb, ${verdict.color} 45%, transparent)` }}
          role="status"
        >
          <span className="flex items-center gap-2 text-base font-semibold" style={{ color: verdict.color }}>
            <span className="pulse-dot inline-block size-2.5 rounded-full" style={{ background: verdict.color, color: verdict.color }} aria-hidden="true" />
            {verdict.title}
          </span>
          <span className="text-sm text-ink-2">
            Miss {fmtLen(approach.miss_distance_km)} · relative speed {fmtNum(approach.relative_speed_km_s, 2)} km/s · Pc {fmtProb(approach.pc_assumed_covariance)} (assumed covariance)
          </span>
          <span className="w-full text-xs text-ink-2">{verdict.detail}</span>
        </div>
      )}

      {scene ? (
        <>
          <canvas ref={canvasRef} className="mt-4 block h-[380px] w-full rounded-xl sm:h-[440px]" style={{ background: "radial-gradient(ellipse at center, color-mix(in srgb, var(--series-1) 8%, transparent), transparent 70%)" }} role="img" aria-label={`Animation of ${names[0]} and ${names[1]} passing at ${fmtLen(approach.miss_distance_km)}: ${verdict?.title}`} />
          <div className="mt-3 flex flex-wrap items-center gap-3">
            <button type="button" className={primaryButton} onClick={() => { if (u >= 1) setU(-1); setPlaying((p) => !p); }}>
              {playing ? "Pause" : u >= 1 ? "Replay" : "Play"}
            </button>
            <button type="button" className={secondaryButton} onClick={() => { setPlaying(false); setU(0); }}>
              Jump to TCA
            </button>
            <input
              type="range" min={-1} max={1} step={0.001} value={u} aria-label="Time around closest approach"
              onChange={(e) => { setPlaying(false); setU(Number(e.target.value)); }}
              className="min-w-[10rem] flex-1 accent-[var(--series-1)]"
            />
          </div>
          <p className="mt-2 text-xs text-ink-2">
            Straight-line motion along each object's velocity at TCA (accurate within a few minutes of TCA). Glows: assumed 1σ position uncertainty; dashed circle: combined hard-body radius. Geometry from public TLEs, so indicative only.
          </p>
        </>
      ) : (
        <p className="mt-4 text-sm text-ink-2">The state vectors needed for the animation are missing from this response.</p>
      )}
    </section>
  );
}
