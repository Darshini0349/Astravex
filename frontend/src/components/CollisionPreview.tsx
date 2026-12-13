// 10-second collision preview: both objects propagated with SGP4 (our API) from TCA − 10 min to TCA + 2 min, mapped onto
// 10 s of animation. Three.js renders into an off-screen WebGL canvas that is composited, with every overlay, onto one
// 2-D canvas: what you see is exactly what "Download video" records.
import { useCallback, useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Link } from "react-router";
import * as THREE from "three";
import { apiRequest } from "../api";

export interface PreviewSpec {
  id1: number; name1: string; id2: number; name2: string;
  tca: string; missKm: number; speedKmS: number; pc: number | null; rec: "MANOEUVRE" | "REVIEW REQUIRED" | "NO-MANOEUVRE"; report?: string;
}
interface Obj { norad_id: number; name: string; kind: string | null; ecef_km: number[][]; orbit_ecef_km: number[][] }
interface Track { start_utc: string; step_s: number; tca_utc: string; objects: Obj[]; engine?: { miss_distance_km: number } }

const W = 1280, H = 720, DUR = 10;
const BEFORE = 600, AFTER = 120;
const C = { blue: "#1E8FFF", orange: "#F59E42", red: "#FF3B5C", cyan: "#22D3EE", text: "#F5F8FF", sub: "#A9B4C8", amber: "#FBBF24", green: "#22C55E" };
const KIND: Record<string, string> = { active: "Satellite", inactive: "Dead satellite", rocket: "Rocket body", debris: "Debris", unknown: "Object" };

/** Animation second → seconds from TCA (−600 … +120), slow motion around the closest approach. */
function simAt(u: number): number {
  const seg = (a: number, b: number, x0: number, x1: number, x: number) => x0 + ((x1 - x0) * (x - a)) / (b - a);
  if (u <= 2) return seg(0, 2, -600, -480, u);
  if (u <= 6) return seg(2, 6, -480, -6, u);
  if (u <= 8) { const x = (u - 6) - 1; return 6 * x * Math.abs(x); } // −6 s … +6 s, slowest at the closest approach
  return seg(8, 10, 6, 120, u);
}
const ease = (x: number) => (x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x));
const fmtDist = (km: number) => (km < 1 ? `${Math.round(km * 1000)} m` : km < 100 ? `${km.toFixed(1)} km` : `${Math.round(km).toLocaleString()} km`);
const ist = (ms: number) => new Intl.DateTimeFormat("en-IN", { timeZone: "Asia/Kolkata", day: "2-digit", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit", hour12: false }).format(new Date(ms)) + " IST";
const oneIn = (pc: number | null) => (!pc ? "—" : pc >= 0.5 ? "1 in 2" : `1 in ${Math.round(1 / pc).toLocaleString()}`);

function useTrack(s: PreviewSpec) {
  const [track, setTrack] = useState<Track | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    const q = `/satellites/pair-track?a=${s.id1}&b=${s.id2}&tca_utc=${encodeURIComponent(s.tca)}&before_s=${BEFORE}&after_s=${AFTER}&step_s=1`;
    apiRequest<Track>(q).then(setTrack, (e) => setErr(String(e?.message ?? e)));
  }, [s.id1, s.id2, s.tca]);
  return { track, err };
}

/** Positions relative to the pair's midpoint at TCA (float64 → small float32 numbers), B aligned to the predicted miss. */
function prepare(track: Track, s: PreviewSpec) {
  const [A, B] = track.objects;
  const t0 = Date.parse(track.start_utc), tca = Date.parse(s.tca);
  const kT = (tca - t0) / 1000 / track.step_s; // fractional sample index of the alert's TCA
  const n = A.ecef_km.length;
  const lerp = (p: number[][], k: number) => {
    const i = Math.max(0, Math.min(n - 2, Math.floor(k))), f = k - i;
    return [0, 1, 2].map((j) => p[i][j] + (p[i + 1][j] - p[i][j]) * f);
  };
  // this engine's closest approach near the alert's TCA (relative motion is straight over a few seconds)
  let best = kT, bestD = Infinity;
  for (let k = Math.max(0, kT - 30); k <= Math.min(n - 1, kT + 30); k += 0.01) {
    const a = lerp(A.ecef_km, k), b = lerp(B.ecef_km, k);
    const d = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    if (d < bestD) { bestD = d; best = k; }
  }
  const a0 = lerp(A.ecef_km, best), b0 = lerp(B.ecef_km, best);
  const rel = [b0[0] - a0[0], b0[1] - a0[1], b0[2] - a0[2]];
  const scale = bestD > 0 ? s.missKm / bestD - 1 : 0; // constant shift of B so the gap at TCA equals the predicted miss
  const shift = rel.map((x) => x * scale);
  const timeShift = (best - kT) * track.step_s; // seconds: our TCA vs the alert's
  const mid = [(a0[0] + b0[0] + shift[0]) / 2, (a0[1] + b0[1] + shift[1]) / 2, (a0[2] + b0[2] + shift[2]) / 2];
  const toV = (p: number[], add = [0, 0, 0]) => new THREE.Vector3(p[0] + add[0] - mid[0], p[2] + add[2] - mid[2], -(p[1] + add[1] - mid[1]));
  return {
    at: (tSim: number) => { // seconds from TCA
      const k = kT + (tSim + timeShift) / track.step_s;
      return [toV(lerp(A.ecef_km, k)), toV(lerp(B.ecef_km, k), shift)];
    },
    orbitA: A.orbit_ecef_km.map((p) => toV(p)), orbitB: B.orbit_ecef_km.map((p) => toV(p, shift)),
    earth: toV([0, 0, 0]), engineMiss: bestD, timeShift, A, B,
  };
}

function glowTexture(color: string) {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d")!;
  const gr = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  gr.addColorStop(0, "#ffffff");
  gr.addColorStop(0.25, color);
  gr.addColorStop(1, "rgba(0,0,0,0)");
  g.fillStyle = gr;
  g.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}

export function CollisionPreview({ spec, onClose }: { spec: PreviewSpec; onClose: () => void }) {
  const { track, err } = useTrack(spec);
  const view = useRef<HTMLCanvasElement>(null);
  const [phase, setPhase] = useState<"loading" | "playing" | "done">("loading");
  const [recording, setRecording] = useState(false);
  const run = useRef<{ start: number; raf: number } | null>(null);
  const sceneRef = useRef<{ render: (u: number) => void; dispose: () => void } | null>(null);

  // build the scene once the track is in
  useEffect(() => {
    if (!track || !view.current) return;
    const P = prepare(track, spec);
    const glCanvas = document.createElement("canvas");
    glCanvas.width = W;
    glCanvas.height = H;
    const renderer = new THREE.WebGLRenderer({ canvas: glCanvas, antialias: true, alpha: false });
    renderer.setSize(W, H, false);
    renderer.setClearColor(0x02060f);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(40, W / H, 0.01, 200000);
    // stars
    const sg = new THREE.BufferGeometry();
    const sp = new Float32Array(3000 * 3);
    for (let i = 0; i < 3000; i++) { const v = new THREE.Vector3().randomDirection().multiplyScalar(90000); sp.set([v.x, v.y, v.z], i * 3); }
    sg.setAttribute("position", new THREE.BufferAttribute(sp, 3));
    const stars = new THREE.Points(sg, new THREE.PointsMaterial({ color: 0xbfd4ff, size: 1.4, sizeAttenuation: false }));
    scene.add(stars);
    // Earth (km), lit by a fixed sun from the camera's side
    const tex = new THREE.TextureLoader().load("/textures/earth_day_2k.jpg");
    tex.colorSpace = THREE.SRGBColorSpace;
    const earth = new THREE.Mesh(new THREE.SphereGeometry(6371, 96, 64), new THREE.MeshPhongMaterial({ map: tex, shininess: 8 }));
    earth.position.copy(P.earth);
    scene.add(earth);
    const atm = new THREE.Mesh(new THREE.SphereGeometry(6371 * 1.025, 64, 48), new THREE.ShaderMaterial({
      vertexShader: "varying vec3 vN; varying vec3 vW; void main(){ vN = normalize(mat3(modelMatrix)*normal); vec4 w = modelMatrix*vec4(position,1.); vW = w.xyz; gl_Position = projectionMatrix*viewMatrix*w; }",
      fragmentShader: "varying vec3 vN; varying vec3 vW; void main(){ vec3 v = normalize(cameraPosition - vW); float r = pow(clamp(0.78 + dot(v, normalize(vN)), 0.0, 1.0), 4.0); gl_FragColor = vec4(vec3(0.12,0.56,1.0)*r*1.8, r); }",
      side: THREE.BackSide, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false,
    }));
    atm.position.copy(P.earth);
    scene.add(atm);
    scene.add(new THREE.AmbientLight(0xffffff, 0.9));
    const sun = new THREE.DirectionalLight(0xffffff, 1.6);
    scene.add(sun);
    // orbits
    const line = (pts: THREE.Vector3[], color: string, opacity: number) => {
      const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color, transparent: true, opacity }));
      scene.add(l);
      return l;
    };
    line(P.orbitA, C.blue, 0.7);
    line(P.orbitB, C.orange, 0.7);
    // the two objects (constant on-screen size: enlarged for visibility)
    const sprite = (color: string) => {
      const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTexture(color), sizeAttenuation: false, depthTest: false, transparent: true }));
      s.scale.set(0.075, 0.075, 1);
      scene.add(s);
      return s;
    };
    const sa = sprite(C.blue), sb = sprite(C.orange);
    // warning ring + dashed link
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.92, 1, 64), new THREE.MeshBasicMaterial({ color: C.red, transparent: true, opacity: 0, side: THREE.DoubleSide, depthTest: false }));
    scene.add(ring);
    const linkGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]);
    const link = new THREE.Line(linkGeo, new THREE.LineDashedMaterial({ color: C.red, dashSize: 1, gapSize: 1, transparent: true, opacity: 0, depthTest: false }));
    scene.add(link);

    const ctx = view.current.getContext("2d")!;
    const tcaMs = Date.parse(spec.tca);
    const kindA = KIND[P.A.kind ?? "unknown"] ?? "Object", kindB = KIND[P.B.kind ?? "unknown"] ?? "Object";
    // camera direction at TCA: above the pair, across the line of relative motion
    const [pa0, pb0] = P.at(0), [pa1, pb1] = P.at(1);
    const relV = pb1.clone().sub(pa1).sub(pb0.clone().sub(pa0));
    const up = P.earth.clone().negate().normalize();
    const side = new THREE.Vector3().crossVectors(relV, up).normalize();
    const viewDir = up.clone().multiplyScalar(0.28).add(side.multiplyScalar(0.96)).normalize();
    sun.position.copy(viewDir.clone().multiplyScalar(0.6).add(up).multiplyScalar(1e5));
    const wideDir = up.clone().multiplyScalar(0.9).add(viewDir.clone().multiplyScalar(0.3)).normalize();

    const project = (v: THREE.Vector3) => { const p = v.clone().project(camera); return { x: ((p.x + 1) / 2) * W, y: ((1 - p.y) / 2) * H, ok: p.z < 1 }; };
    const label = (v: THREE.Vector3, color: string, lines: string[], dx: number, alpha: number) => {
      const p = project(v);
      if (!p.ok || alpha <= 0) return;
      ctx.globalAlpha = alpha;
      ctx.textAlign = dx > 0 ? "left" : "right";
      ctx.font = "600 17px Inter, Segoe UI, sans-serif";
      ctx.fillStyle = color;
      ctx.fillText(lines[0], p.x + dx, p.y - 6);
      ctx.font = "13px Inter, Segoe UI, sans-serif";
      ctx.fillStyle = C.sub;
      ctx.fillText(lines[1], p.x + dx, p.y + 13);
      ctx.globalAlpha = 1;
    };
    const panel = (x: number, y: number, w: number, h: number, border: string) => {
      ctx.fillStyle = "rgba(8,18,36,0.78)";
      ctx.strokeStyle = border;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(x, y, w, h, 14);
      ctx.fill();
      ctx.stroke();
    };

    const render = (u: number) => {
      const t = simAt(u);
      const [pa, pb] = P.at(t);
      const mid = pa.clone().add(pb).multiplyScalar(0.5);
      const sep = pa.distanceTo(pb);
      // camera: wide on Earth → fly to the pair → follow, closing in → hold at the approach → pull back slightly
      const close = Math.max(spec.missKm * 12, 0.25); // camera distance at the approach: the gap fills a good part of the frame
      const path = u < 2 ? 1400 : u < 6 ? 1400 * Math.pow(close / 1400, ease((u - 2) / 4)) : u < 8 ? close : close + (u - 8) * 30;
      const followD = Math.max(path, sep * 1.5); // keep both objects in the frame
      const followPos = mid.clone().add(viewDir.clone().multiplyScalar(followD));
      const widePos = P.earth.clone().add(wideDir.clone().multiplyScalar(26000));
      const k = ease(u / 2);
      camera.position.copy(u < 2 ? widePos.clone().lerp(mid.clone().add(viewDir.clone().multiplyScalar(1400)), k) : followPos);
      camera.up.copy(up);
      // aim a little above the pair so Earth's curve sits in the lower part of the frame
      const lift = up.clone().multiplyScalar(followD * 0.12);
      const look = u < 2 ? P.earth.clone().lerp(mid.clone().add(lift), k) : mid.clone().add(lift);
      camera.lookAt(look);
      sa.position.copy(pa);
      sb.position.copy(pb);
      // ring + dashed link around the closest approach
      const warn = u >= 5.6 && u <= 8.6 ? Math.min(1, (u - 5.6) / 0.4) * Math.min(1, (8.6 - u) / 0.4) : 0;
      ring.position.copy(mid);
      ring.quaternion.copy(camera.quaternion);
      const rs = Math.max(sep, spec.missKm) * 0.9 * (1 + 0.12 * Math.sin(u * 12));
      ring.scale.setScalar(rs);
      (ring.material as THREE.MeshBasicMaterial).opacity = warn * 0.9;
      linkGeo.setFromPoints([pa, pb]);
      link.computeLineDistances();
      (link.material as THREE.LineDashedMaterial).dashSize = sep / 14;
      (link.material as THREE.LineDashedMaterial).gapSize = sep / 14;
      (link.material as THREE.LineDashedMaterial).opacity = warn;
      renderer.render(scene, camera);

      // ---- composite + overlays (all inside the canvas, so they are in the recording)
      ctx.drawImage(glCanvas, 0, 0, W, H);
      ctx.textBaseline = "alphabetic";
      // header
      ctx.font = "700 20px Inter, Segoe UI, sans-serif";
      ctx.fillStyle = C.text;
      ctx.textAlign = "left";
      ctx.fillText("ASTRAVEX · Collision preview", 28, 42);
      ctx.font = "14px Inter, Segoe UI, sans-serif";
      ctx.fillStyle = C.sub;
      ctx.fillText(`${spec.name1} × ${spec.name2}`, 28, 64);
      // labels
      const la = ease((u - 0.8) / 0.8);
      // the leading object's label goes on its own side of the pair, so the two never overlap
      const sa2 = project(pa), sb2 = project(pb), aLeft = sa2.x <= sb2.x;
      label(pa, C.blue, [spec.name1, `NORAD ${spec.id1} · ${kindA}`], aLeft ? -26 : 26, la);
      label(pb, C.orange, [spec.name2, `NORAD ${spec.id2} · ${kindB}`], aLeft ? 26 : -26, la);
      // countdown + live separation
      if (u >= 1.6 && u < 8.6) {
        const a = Math.min(1, (u - 1.6) / 0.4);
        ctx.globalAlpha = a;
        panel(W - 330, 24, 302, 96, "rgba(56,140,255,0.35)");
        ctx.textAlign = "left";
        ctx.font = "12px Inter, Segoe UI, sans-serif";
        ctx.fillStyle = C.sub;
        ctx.fillText("TIME TO CLOSEST APPROACH", W - 310, 50);
        ctx.fillText("SEPARATION", W - 140, 50);
        const tt = Math.abs(t), sign = t < 0 ? "T − " : "T + ";
        ctx.font = "700 26px Inter, Segoe UI, sans-serif";
        ctx.fillStyle = C.text;
        ctx.fillText(`${sign}${String(Math.floor(tt / 60)).padStart(2, "0")}:${String(Math.floor(tt % 60)).padStart(2, "0")}`, W - 310, 90);
        ctx.fillStyle = sep < 1 ? C.red : C.cyan;
        ctx.fillText(fmtDist(sep), W - 140, 90);
        ctx.globalAlpha = 1;
      }
      // closest approach card
      if (warn > 0) {
        ctx.globalAlpha = warn;
        panel(W / 2 - 330, H - 176, 660, 104, "rgba(255,59,92,0.6)");
        ctx.textAlign = "center";
        ctx.font = "700 24px Inter, Segoe UI, sans-serif";
        ctx.fillStyle = C.red;
        ctx.fillText(`CLOSEST APPROACH · ${fmtDist(spec.missKm)}`, W / 2, H - 136);
        ctx.font = "15px Inter, Segoe UI, sans-serif";
        ctx.fillStyle = C.text;
        ctx.fillText(`${ist(tcaMs)} · relative speed ${spec.speedKmS.toFixed(1)} km/s · Pc ${oneIn(spec.pc)}`, W / 2, H - 104);
        ctx.globalAlpha = 1;
      }
      // end card
      if (u >= 8.4) {
        const a = Math.min(1, (u - 8.4) / 0.5);
        ctx.globalAlpha = a;
        panel(W / 2 - 300, H / 2 - 70, 600, 120, "rgba(56,140,255,0.45)");
        ctx.textAlign = "center";
        const left = tcaMs - Date.now();
        const hh = Math.max(0, Math.floor(left / 3.6e6)), mm = Math.max(0, Math.floor((left % 3.6e6) / 60000));
        ctx.font = "700 22px Inter, Segoe UI, sans-serif";
        ctx.fillStyle = C.text;
        ctx.fillText(left > 0 ? `Predicted near miss in ${hh} h ${String(mm).padStart(2, "0")} m` : "Predicted near miss (time has passed)", W / 2, H / 2 - 26);
        ctx.font = "600 17px Inter, Segoe UI, sans-serif";
        ctx.fillStyle = spec.rec === "MANOEUVRE" ? C.red : spec.rec === "REVIEW REQUIRED" ? C.amber : C.green;
        ctx.fillText(`Recommendation: ${spec.rec}`, W / 2, H / 2 + 8);
        ctx.font = "13px Inter, Segoe UI, sans-serif";
        ctx.fillStyle = C.sub;
        ctx.fillText(`Miss ${fmtDist(spec.missKm)} · no impact is predicted`, W / 2, H / 2 + 34);
        ctx.globalAlpha = 1;
      }
      // honesty line
      ctx.textAlign = "center";
      ctx.font = "12px Inter, Segoe UI, sans-serif";
      ctx.fillStyle = C.sub;
      ctx.fillText("Simulation based on public TLEs (SGP4), aligned to the predicted miss distance. Objects enlarged for visibility; distances are real.", W / 2, H - 18);
    };
    sceneRef.current = {
      render,
      dispose: () => { renderer.dispose(); scene.traverse((o) => { const m = o as THREE.Mesh; m.geometry?.dispose?.(); }); },
    };
    render(0);
    (window as unknown as { __astravexPreview?: (u: number) => void }).__astravexPreview = (u: number) => { if (run.current) { cancelAnimationFrame(run.current.raf); run.current = null; } render(u); };
    setPhase("playing");
    return () => sceneRef.current?.dispose();
  }, [track, spec]);

  const play = useCallback((onEnd?: () => void) => {
    if (!sceneRef.current) return;
    if (run.current) cancelAnimationFrame(run.current.raf);
    setPhase("playing");
    const start = performance.now();
    const tick = (now: number) => {
      const u = Math.min(DUR, (now - start) / 1000);
      sceneRef.current?.render(u);
      if (u < DUR) run.current = { start, raf: requestAnimationFrame(tick) };
      else { run.current = null; setPhase("done"); onEnd?.(); }
    };
    run.current = { start, raf: requestAnimationFrame(tick) };
  }, []);

  useEffect(() => { if (phase === "playing" && sceneRef.current && !run.current) play(); }, [phase, play]);
  useEffect(() => () => { if (run.current) cancelAnimationFrame(run.current.raf); }, []);
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [onClose]);

  const download = () => {
    const cv = view.current;
    if (!cv || recording) return;
    const types = ["video/mp4;codecs=avc1", "video/mp4", "video/webm;codecs=vp9", "video/webm"];
    const type = types.find((t) => typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported(t));
    if (!type) return;
    const stream = cv.captureStream(30);
    const rec = new MediaRecorder(stream, { mimeType: type, videoBitsPerSecond: 6_000_000 });
    const chunks: Blob[] = [];
    rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    rec.onstop = () => {
      const ext = type.startsWith("video/mp4") ? "mp4" : "webm";
      const safe = (s: string) => s.replace(/[^A-Za-z0-9-]+/g, "-").replace(/^-|-$/g, "");
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob(chunks, { type: type.split(";")[0] }));
      a.download = `ASTRAVEX_${safe(spec.name1)}_${safe(spec.name2)}_${spec.tca.slice(0, 10)}.${ext}`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 5000);
      setRecording(false);
    };
    setRecording(true);
    rec.start();
    play(() => setTimeout(() => rec.stop(), 150));
  };

  return createPortal(
    <div className="fixed inset-0 z-[100] flex flex-col items-center justify-center gap-3 bg-[rgba(2,6,15,0.94)] p-4" role="dialog" aria-modal="true" aria-label="Collision preview">
      <div className="relative w-full max-w-[min(1280px,calc((100vh-120px)*16/9))]">
        <canvas ref={view} width={W} height={H} className="block aspect-video w-full rounded-[14px] border border-[var(--panel-border)] shadow-[var(--panel-glow)]" />
        {(phase === "loading" || err) && (
          <p className="absolute inset-0 grid place-items-center text-sm text-[var(--text-secondary)]">{err ? `Preview unavailable: ${err}` : "Propagating both orbits with SGP4…"}</p>
        )}
        {recording && <span className="absolute left-4 top-20 rounded-full bg-[rgba(255,59,92,0.15)] px-3 py-1 text-xs font-semibold text-[var(--red-alert)]">● Recording…</span>}
      </div>
      <div className="flex flex-wrap items-center justify-center gap-2">
        <button type="button" className="btn btn-secondary text-sm" disabled={phase === "loading" || recording} onClick={() => play()}>↻ Replay</button>
        <button type="button" className="btn btn-secondary text-sm" disabled={phase === "loading" || recording} onClick={download}>⬇ Download video</button>
        {spec.report && <Link to={spec.report} onClick={onClose} className="btn btn-secondary text-sm">View report</Link>}
        <button type="button" className="btn btn-primary text-sm" onClick={onClose}>Close</button>
      </div>
    </div>,
    document.body,
  );
}

/** "▶ Watch 10-s preview" for approaches in the next 48 h at Manoeuvre or Review level. */
export function PreviewButton({ spec, className = "btn btn-secondary text-sm" }: { spec: PreviewSpec; className?: string }) {
  const [open, setOpen] = useState(false);
  const t = Date.parse(spec.tca) - Date.now();
  if (!(t > 0 && t <= 48 * 3.6e6) || spec.rec === "NO-MANOEUVRE") return null;
  return (
    <>
      <button type="button" className={className} onClick={(e) => { e.stopPropagation(); e.preventDefault(); setOpen(true); }}>▶ Watch 10-s preview</button>
      {open && <CollisionPreview spec={spec} onClose={() => setOpen(false)} />}
    </>
  );
}

/** A preview spec from a live (SOCRATES) close approach. */
export function specFromConj(c: { norad_id_1: number; name_1: string; norad_id_2: number; name_2: string; tca_utc: string; min_range_km: number; relative_speed_km_s: number; pc_estimate?: number | null },
  rec: PreviewSpec["rec"], pc?: number | null, report?: string): PreviewSpec {
  return { id1: c.norad_id_1, name1: c.name_1, id2: c.norad_id_2, name2: c.name_2, tca: c.tca_utc, missKm: c.min_range_km,
    speedKmS: c.relative_speed_km_s, pc: pc ?? c.pc_estimate ?? null, rec, report };
}
