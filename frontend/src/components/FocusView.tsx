// 3-D focus view: Earth, this satellite's orbit, its riskiest objects' orbits (red) and nearby objects now (points),
// with a time slider from now to +48 h. Earth-fixed positions every 5 min from /satellites/{id}/timeline.
import { Html, Line, OrbitControls } from "@react-three/drei";
import { Canvas, useFrame, useLoader, useThree } from "@react-three/fiber";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import type { Nearest, Timeline } from "../lib/inspector";

const R = 6371;
const toV = (p: number[]) => new THREE.Vector3(p[0] / R, p[2] / R, -p[1] / R);

/** Position at fractional step t: great-circle interpolation of direction, linear in radius (5-min steps). */
function at(path: number[][], t: number): THREE.Vector3 {
  const i = Math.max(0, Math.min(path.length - 2, Math.floor(t)));
  const f = Math.min(1, Math.max(0, t - i));
  const a = toV(path[i]);
  const b = toV(path[i + 1]);
  const ra = a.length(), rb = b.length();
  if (!ra || !rb) return a;
  const q = new THREE.Quaternion().setFromUnitVectors(a.clone().normalize(), b.clone().normalize());
  const qi = new THREE.Quaternion().slerp(q, f);
  return a.clone().normalize().applyQuaternion(qi).multiplyScalar(ra + (rb - ra) * f);
}

/** One orbit around step t, smoothed (about 100 min of path). */
function orbitAround(path: number[][], t: number, half = 10): THREE.Vector3[] {
  const pts: THREE.Vector3[] = [];
  const a = Math.max(0, Math.min(path.length - 1 - 2 * half, t - half));
  for (let s = a; s <= Math.min(path.length - 1, a + 2 * half); s += 0.25) pts.push(at(path, s));
  return pts.length > 1 ? pts : [toV(path[0]), toV(path[0])];
}

function Earth() {
  const tex = useLoader(THREE.TextureLoader, "/textures/earth_day_1k.jpg");
  tex.colorSpace = THREE.SRGBColorSpace;
  return (
    <mesh>
      <sphereGeometry args={[1, 64, 48]} />
      <meshBasicMaterial map={tex} />
    </mesh>
  );
}

function Follow({ target }: { target: THREE.Vector3 }) {
  const controls = useThree((s) => s.controls) as unknown as { target: THREE.Vector3; update: () => void } | null;
  const camera = useThree((s) => s.camera);
  const last = useRef<THREE.Vector3 | null>(null);
  useFrame(() => {
    if (!controls) return;
    const delta = last.current ? target.clone().sub(last.current) : null;
    if (!last.current) camera.position.copy(target.clone().multiplyScalar(1.55));
    else camera.position.add(delta!);
    controls.target.copy(target);
    controls.update();
    last.current = target.clone();
  });
  return null;
}

const fmtMiss = (km: number | null) => (km === null ? "?" : km < 1 ? `${Math.round(km * 1000)} m` : `${km.toFixed(2)} km`);

export function FocusView({ tl, nearest, highlight: picked, jumpTo }: { tl: Timeline; nearest: Nearest | null; highlight: number | null; jumpTo: number | null }) {
  const last = tl.primary_ecef_km.length - 1;
  const stepOf = (iso: string) => (Date.parse(iso) - Date.parse(tl.start_utc)) / 60000 / tl.step_min;
  // every closest approach: where it happens (this satellite's position at that moment), with whom, how close, when
  const tcas = useMemo(() => tl.series.filter((s) => s.tca_utc && stepOf(s.tca_utc) >= 0 && stepOf(s.tca_utc) <= last).map((s, i) => ({
    s, i, step: stepOf(s.tca_utc!), pos: at(tl.primary_ecef_km, stepOf(s.tca_utc!)),
  // eslint-disable-next-line react-hooks/exhaustive-deps
  })), [tl, last]);
  const first = tcas[0];
  const [focus, setFocus] = useState<number | null>(first?.s.norad_id ?? null);
  const [t, setT] = useState(first ? first.step : 0);
  useEffect(() => { if (picked !== null) setFocus(picked); }, [picked]);
  const highlight = focus;
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    if (jumpTo !== null) {
      setT(Math.max(0, Math.min(last, jumpTo)));
      setPlaying(false);
    }
  }, [jumpTo, last]);
  useEffect(() => {
    if (!playing) return;
    let raf = 0;
    let prev = performance.now();
    const tick = (now: number) => {
      setT((v) => {
        const n = v + ((now - prev) / 1000) * 6; // 6 steps (30 min) per second
        if (n >= last) {
          setPlaying(false);
          return last;
        }
        return n;
      });
      prev = now;
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, last]);

  const me = at(tl.primary_ecef_km, t);
  const myOrbit = useMemo(() => orbitAround(tl.primary_ecef_km, Math.round(t * 4) / 4), [tl, t]);
  const others = tl.series.map((s) => ({ s, pos: at(s.ecef_km, t), orbit: orbitAround(s.ecef_km, Math.round(t * 4) / 4) }));
  const near = useMemo(() => (nearest ? nearest.objects.map((o) => toV(o.ecef_km)) : []), [nearest]);
  const when = new Date(Date.parse(tl.start_utc) + t * tl.step_min * 60000);
  const hl = highlight !== null ? tl.series.find((s) => s.norad_id === highlight) : null;
  const sepNow = hl ? at(hl.ecef_km, t).distanceTo(me) * R : null;
  const goTo = (k: (typeof tcas)[number]) => { setPlaying(false); setFocus(k.s.norad_id); setT(k.step); };

  return (
    <div>
      <div className="relative h-[380px] overflow-hidden rounded-lg bg-black/60">
        <Canvas camera={{ fov: 40, near: 0.0005, far: 50 }} dpr={[1, 1.5]}>
          <ambientLight intensity={0.7} />
          <directionalLight position={[5, 3, 5]} intensity={1.6} />
          <Earth />
          <Line points={myOrbit} color="#4cc3ff" lineWidth={2.2} />
          <mesh position={me}><sphereGeometry args={[0.012, 16, 12]} /><meshBasicMaterial color="#9fe6ff" /></mesh>
          {others.map(({ s, pos, orbit }) => {
            const on = s.norad_id === highlight;
            const col = s.recommendation === "MANOEUVRE" || on ? "#ff4d5e" : s.recommendation === "REVIEW REQUIRED" ? "#ffb547" : "#ff7a85";
            return (
              <group key={s.norad_id}>
                <Line points={orbit} color={col} lineWidth={on ? 2.2 : 1} transparent opacity={on ? 1 : 0.55} />
                <mesh position={pos}><sphereGeometry args={[on ? 0.01 : 0.007, 12, 10]} /><meshBasicMaterial color={col} /></mesh>
              </group>
            );
          })}
          {tcas.map((k) => {
            const on = k.s.norad_id === highlight;
            const here = Math.abs(t - k.step) < 0.6;
            return (
              <group key={`tca-${k.s.norad_id}`} position={k.pos}>
                <mesh><sphereGeometry args={[on ? 0.02 : 0.013, 16, 12]} /><meshBasicMaterial color="#ff2d46" transparent opacity={here ? 0.9 : 0.45} wireframe /></mesh>
                <Html center distanceFactor={undefined} zIndexRange={[20, 0]} style={{ pointerEvents: "none" }}>
                  <div className={`tca-tag ${on ? "on" : ""} ${here ? "here" : ""}`}>
                    ✕ {k.s.name}<br /><b>{fmtMiss(k.s.miss_distance_km)}</b> · +{((k.step * tl.step_min) / 60).toFixed(1)} h
                  </div>
                </Html>
              </group>
            );
          })}
          {hl && <Html position={at(hl.ecef_km, t)} center style={{ pointerEvents: "none" }}><div className="obj-tag">{hl.name}</div></Html>}
          {t < 1 && near.map((p, i) => <mesh key={i} position={p}><sphereGeometry args={[0.004, 8, 6]} /><meshBasicMaterial color="#c8d2e0" /></mesh>)}
          <OrbitControls makeDefault enablePan={false} minDistance={0.05} maxDistance={8} />
          <Follow target={me} />
        </Canvas>
        <div className="pointer-events-none absolute left-3 top-3 text-xs text-ink-2">
          <div><span style={{ color: "#4cc3ff" }}>━</span> this satellite · <span style={{ color: "#ff4d5e" }}>━</span> risky objects · <span style={{ color: "#ff2d46" }}>✕</span> closest approach · <span style={{ color: "#c8d2e0" }}>●</span> nearby now</div>
          {hl && sepNow !== null && (() => {
            const k = tcas.find((x) => x.s.norad_id === hl.norad_id);
            const atTca = k && Math.abs(t - k.step) < 0.6;
            return <div className="tabular mt-1 text-white">{atTca
              ? <>Closest approach with <b>{hl.name}</b>: <b style={{ color: "#ff6b7d" }}>{fmtMiss(hl.miss_distance_km)}</b> (not to scale)</>
              : <>{hl.name}: ≈ {sepNow < 1 ? `${Math.round(sepNow * 1000)} m` : `${sepNow.toFixed(0)} km`} apart now</>}</div>;
          })()}
        </div>
      </div>
      {tcas.length > 0 && (
        <div className="mt-2 flex flex-wrap items-center gap-2 text-xs">
          <span className="text-ink-2">Jump to closest approach:</span>
          {tcas.map((k) => (
            <button key={k.s.norad_id} type="button" onClick={() => goTo(k)}
              className={`chip ${k.s.norad_id === highlight ? "chip-on" : ""}`} style={{ fontSize: "0.75rem", padding: "0.2rem 0.6rem" }}>
              ✕ {k.s.name} · {fmtMiss(k.s.miss_distance_km)} · +{((k.step * tl.step_min) / 60).toFixed(1)} h
            </button>
          ))}
        </div>
      )}
      <div className="mt-2 flex items-center gap-3">
        <button type="button" className="btn btn-secondary px-3 py-1 text-sm" onClick={() => { if (t >= last) setT(0); setPlaying((p) => !p); }}>
          {playing ? "❚❚ Pause" : "▶ Play"}
        </button>
        <input type="range" min={0} max={last} step={0.05} value={t} aria-label="Time from now to 48 hours ahead"
          onChange={(e) => { setPlaying(false); setT(Number(e.target.value)); }} className="flex-1" />
        <span className="tabular w-44 text-right text-xs text-ink-2">+{((t * tl.step_min) / 60).toFixed(1)} h · {when.toISOString().slice(5, 16).replace("T", " ")} UTC</span>
      </div>
    </div>
  );
}
