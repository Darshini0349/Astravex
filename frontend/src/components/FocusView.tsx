// 3-D focus view: Earth, this satellite's orbit, its riskiest objects' orbits (red/amber) and nearby objects now (points),
// with a time slider from now to +48 h. Earth-fixed positions every 5 min from /satellites/{id}/timeline.
// Playback time lives in a ref and the scene is moved inside useFrame, so playing never re-renders React per frame.
// Each closest approach is drawn as a pulsing danger zone; orbit lines are built once and windowed in the shader.
import { Html, OrbitControls } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { memo, useEffect, useMemo, useRef, useState, type MutableRefObject } from "react";
import * as THREE from "three";
import { Line2 } from "three/examples/jsm/lines/Line2.js";
import { LineGeometry } from "three/examples/jsm/lines/LineGeometry.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import type { Kind, Nearest, Timeline } from "../lib/inspector";
import { spacecraftFor } from "../lib/spacecraft";
import { Earth as LitEarth, loadHdTextures, loadTextures, sunVec, updateSun, type Tex } from "../mission/Globe";

const R = 6371;
const toV = (p: number[]) => new THREE.Vector3(p[0] / R, p[2] / R, -p[1] / R);
const SUB = 6;             // orbit line samples per 5-min step (smooth curves)
const HALF = 10;           // orbit window: ±10 steps (about one low orbit), as before
const NEAR_STEPS = 6;      // "approaching" = within 30 min of the closest approach
const RED = "#ff2d46", AMBER = "#ffb547", MINE = "#4cc3ff";

/** Position at fractional step t: great-circle interpolation of direction, linear in radius (5-min steps). */
const _q = new THREE.Quaternion(), _qi = new THREE.Quaternion(), _a = new THREE.Vector3(), _b = new THREE.Vector3();
function at(path: number[][], t: number, out = new THREE.Vector3()): THREE.Vector3 {
  const i = Math.max(0, Math.min(path.length - 2, Math.floor(t)));
  const f = Math.min(1, Math.max(0, t - i));
  const a = _a.copy(toV(path[i])), b = _b.copy(toV(path[i + 1]));
  const ra = a.length(), rb = b.length();
  if (!ra || !rb) return out.copy(a);
  _q.setFromUnitVectors(a.clone().normalize(), b.clone().normalize());
  _qi.identity().slerp(_q, f);
  return out.copy(a).normalize().applyQuaternion(_qi).multiplyScalar(ra + (rb - ra) * f);
}

const fmtMiss = (km: number | null) => (km === null ? "?" : km < 1 ? `${Math.round(km * 1000)} m` : `${km.toFixed(2)} km`);
const fmtSep = (km: number) => (km < 1 ? `${Math.round(km * 1000)} m` : km < 100 ? `${km.toFixed(1)} km` : `${Math.round(km)} km`);
const mmss = (steps: number, stepMin: number) => {
  const s = Math.max(0, Math.round(steps * stepMin * 60));
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
};
const riskCol = (rec: string | null | undefined) => (rec === "REVIEW REQUIRED" ? AMBER : RED);

// ------------------------------------------------------------------------------------------------ orbit lines

const uT = { value: 0 }; // shared playback time (steps) for every orbit-line shader

/** A fat line through the whole 48-h path, built once; the shader shows only ±HALF steps around the playback time. */
function makeOrbitLine(path: number[][], color: string, width: number, opacity: number): Line2 {
  const n = (path.length - 1) * SUB + 1;
  const pos = new Float32Array(n * 3);
  const v = new THREE.Vector3();
  for (let k = 0; k < n; k++) { at(path, k / SUB, v); pos.set([v.x, v.y, v.z], k * 3); }
  const geo = new LineGeometry();
  geo.setPositions(pos);
  const steps = new Float32Array(n - 1);
  for (let k = 0; k < n - 1; k++) steps[k] = (k + 0.5) / SUB;
  geo.setAttribute("aStep", new THREE.InstancedBufferAttribute(steps, 1));
  const mat = new LineMaterial({ color, linewidth: width, transparent: true, opacity, depthWrite: false });
  mat.onBeforeCompile = (sh) => {
    sh.uniforms.uT = uT;
    sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nattribute float aStep;\nvarying float vStep;")
      .replace("void main() {", "void main() {\nvStep = aStep;");
    sh.fragmentShader = sh.fragmentShader.replace("#include <common>", "#include <common>\nuniform float uT;\nvarying float vStep;")
      .replace("gl_FragColor = vec4( diffuseColor.rgb, alpha );",
        `float dd = abs(vStep - uT); float w = 1.0 - smoothstep(${(HALF - 4).toFixed(1)}, ${HALF.toFixed(1)}, dd);
         gl_FragColor = vec4( diffuseColor.rgb, alpha * w ); if (gl_FragColor.a < 0.004) discard;`);
  };
  mat.customProgramCacheKey = () => "orbit-window";
  const line = new Line2(geo, mat);
  line.computeLineDistances();
  line.frustumCulled = false;
  return line;
}

/** Static bright, thick segment of a path around one moment (the crossing near a closest approach). */
function makeSegment(path: number[][], from: number, to: number, color: string, width: number): Line2 {
  const pts: number[] = [];
  const v = new THREE.Vector3();
  for (let s = Math.max(0, from); s <= Math.min(path.length - 1, to) + 1e-6; s += 1 / SUB) { at(path, s, v); pts.push(v.x, v.y, v.z); }
  if (pts.length < 6) pts.push(...pts);
  const geo = new LineGeometry();
  geo.setPositions(pts);
  const line = new Line2(geo, new LineMaterial({ color, linewidth: width, transparent: true, opacity: 0.95, depthWrite: false }));
  line.frustumCulled = false;
  return line;
}

// ------------------------------------------------------------------------------------------------ scene pieces

function glowTexture(): THREE.Texture {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const g = c.getContext("2d")!;
  const grd = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  grd.addColorStop(0, "rgba(255,255,255,1)");
  grd.addColorStop(0.25, "rgba(255,255,255,0.55)");
  grd.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grd;
  g.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
}
const GLOW = typeof document !== "undefined" ? glowTexture() : null;

/** The mission-control Earth (real Sun, terminator, city lights, NASA clouds, limb glow): 2k first, then 4k. */
function Earth() {
  const [tex, setTex] = useState<Tex | null>(null);
  const [hd, setHd] = useState<Tex | null>(null);
  useEffect(() => { loadTextures().then(setTex).catch(() => undefined); }, []);
  useEffect(() => {
    if (!tex || hd) return;
    const h = setTimeout(() => loadHdTextures().then(setHd).catch(() => undefined), 1200);
    return () => clearTimeout(h);
  }, [tex, hd]);
  const shown = hd ?? tex;
  return shown ? <LitEarth tex={shown} glow /> : null;
}

function Stars() {
  const geo = useMemo(() => {
    const n = 3000, pos = new Float32Array(n * 3), size = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const v = new THREE.Vector3().randomDirection().multiplyScalar(30 + Math.random() * 15);
      pos.set([v.x, v.y, v.z], i * 3);
      size[i] = Math.pow(Math.random(), 5) * 1.6 + 0.6;
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("aSize", new THREE.BufferAttribute(size, 1));
    return g;
  }, []);
  const mat = useMemo(() => new THREE.ShaderMaterial({
    vertexShader: "attribute float aSize; void main(){ gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.); gl_PointSize = aSize; }",
    fragmentShader: "void main(){ float d = length(gl_PointCoord-0.5); if(d>0.5) discard; gl_FragColor = vec4(vec3(1.0,0.98,0.95), smoothstep(0.5,0.1,d)*0.7); }",
    transparent: true, depthWrite: false,
  }), []);
  return <points geometry={geo} material={mat} frustumCulled={false} />;
}

/** A spacecraft model with a faint coloured halo (keeps the colour coding readable). */
function Craft({ name, kind, seed, color, gref }: { name: string; kind?: Kind; seed: number; color: string; gref: (g: THREE.Group | null) => void }) {
  const model = useMemo(() => spacecraftFor(name, kind, seed), [name, kind, seed]);
  return (
    <group ref={gref} userData={{ kind: model.userData.kind, seed }}>
      <primitive object={model} />
      <sprite scale={1.25}>
        <spriteMaterial map={GLOW ?? undefined} color={color} transparent opacity={0.22} depthWrite={false} blending={THREE.AdditiveBlending} />
      </sprite>
    </group>
  );
}

const _x = new THREE.Vector3(), _y = new THREE.Vector3(), _z = new THREE.Vector3(), _v = new THREE.Vector3(), _m = new THREE.Matrix4(), _tq = new THREE.Quaternion(), _e = new THREE.Euler();
/** Size the model to about `px` pixels on screen and orient it: wings facing the Sun, along the velocity; tumble for junk. */
function place(g: THREE.Group, pos: THREE.Vector3, next: THREE.Vector3, camera: THREE.Camera, viewH: number, px: number, time: number) {
  g.position.copy(pos);
  const cam = camera as THREE.PerspectiveCamera;
  const d = cam.position.distanceTo(pos);
  g.scale.setScalar((2 * d * Math.tan((cam.fov * Math.PI) / 360) * px) / viewH);
  _v.subVectors(next, pos);
  if (_v.lengthSq() < 1e-14) _v.set(1, 0, 0);
  _v.normalize();
  const kind = g.userData.kind as string, seed = (g.userData.seed as number) ?? 1;
  if (kind === "satellite") {
    _x.crossVectors(sunVec, _v);
    if (_x.lengthSq() < 1e-6) _x.crossVectors(_v, pos).normalize(); else _x.normalize();   // wing axis: across the track
    _y.copy(sunVec).addScaledVector(_x, -_x.dot(sunVec)).normalize();                     // panels face the Sun
    _z.crossVectors(_x, _y);
    g.quaternion.setFromRotationMatrix(_m.makeBasis(_x, _y, _z));
  } else if (kind === "rocket") {
    _y.copy(_v);
    _x.crossVectors(_y, pos).normalize();
    _z.crossVectors(_x, _y);
    g.quaternion.setFromRotationMatrix(_m.makeBasis(_x, _y, _z));
    g.quaternion.multiply(_tq.setFromEuler(_e.set(time * 0.25 + seed, 0, Math.sin(time * 0.1) * 0.3)));      // slow tumble
  } else {
    g.quaternion.setFromEuler(_e.set(time * 0.6 + seed, time * 0.37 + seed * 2, time * 0.21));
  }
}

interface Tca { s: Timeline["series"][number]; step: number; pos: THREE.Vector3; col: string }
interface Fly { from: THREE.Vector3; to: THREE.Vector3; tFrom: THREE.Vector3; t0: number }

interface SceneProps {
  tl: Timeline; tcas: Tca[]; focus: number | null; near: THREE.Vector3[]; primaryName: string; primaryKind?: Kind;
  tRef: MutableRefObject<number>; playRef: MutableRefObject<boolean>; flyRef: MutableRefObject<Fly | null>;
  onEnd: () => void; onTick: (t: number) => void;
}

const Scene = memo(function Scene({ tl, tcas, focus, near, primaryName, primaryKind, tRef, playRef, flyRef, onEnd, onTick }: SceneProps) {
  const last = tl.primary_ecef_km.length - 1;
  const camera = useThree((s) => s.camera);
  const controls = useThree((s) => s.controls) as unknown as { target: THREE.Vector3; update: () => void } | null;

  // lines: built once per timeline / focus
  const myLine = useMemo(() => makeOrbitLine(tl.primary_ecef_km, MINE, 2.1, 1), [tl]);
  const otherLines = useMemo(() => tl.series.map((s) => {
    const on = s.norad_id === focus;
    const col = on || s.recommendation === "MANOEUVRE" ? "#ff4d5e" : s.recommendation === "REVIEW REQUIRED" ? AMBER : "#ff7a85";
    return makeOrbitLine(s.ecef_km, col, on ? 2.0 : 1.1, on ? 1 : 0.5);
  }), [tl, focus]);
  // the crossing: ±10 min (2 steps) of the risky object's path around each closest approach, bright and thick
  const crossings = useMemo(() => tcas.map((k) => makeSegment(k.s.ecef_km, k.step - 2, k.step + 2, k.col, k.s.norad_id === focus ? 5 : 3)), [tcas, focus]);
  useEffect(() => () => { [myLine, ...otherLines, ...crossings].forEach((l) => { l.geometry.dispose(); (l.material as THREE.Material).dispose(); }); }, [myLine, otherLines, crossings]);

  const size = useThree((s) => s.size);
  useEffect(() => {
    [myLine, ...otherLines, ...crossings].forEach((l) => (l.material as LineMaterial).resolution.set(size.width, size.height));
  }, [size, myLine, otherLines, crossings]);

  // moving things, positioned in useFrame
  const meRef = useRef<THREE.Group | null>(null);
  const objRefs = useRef<(THREE.Group | null)[]>([]);
  const sunLight = useRef<THREE.DirectionalLight>(null);
  const nxt = useMemo(() => new THREE.Vector3(), []);
  const hlTagRef = useRef<THREE.Group>(null);
  const nearRef = useRef<THREE.Group>(null);
  const zoneRefs = useRef<({ core: THREE.Mesh; ring: THREE.Mesh; glow: THREE.Sprite } | null)[]>([]);
  const tagEls = useRef<(HTMLDivElement | null)[]>([]);
  const extraEls = useRef<(HTMLSpanElement | null)[]>([]);
  const dashGeo = useMemo(() => new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(0, 0, 1e-6)]), []);
  const dashRef = useRef<THREE.Line>(null);
  const sepGroup = useRef<THREE.Group>(null);
  const sepEl = useRef<HTMLDivElement>(null);
  const flash = useRef<number[]>([]);
  const prevT = useRef(tRef.current);
  const followLast = useRef<THREE.Vector3 | null>(null);
  const uiAcc = useRef(0);
  const me = useMemo(() => new THREE.Vector3(), []);
  const tmp = useMemo(() => new THREE.Vector3(), []);
  const hlIdx = tl.series.findIndex((s) => s.norad_id === focus);
  const hlTca = tcas.find((k) => k.s.norad_id === focus) ?? null;

  useFrame((state, dtRaw) => {
    const dt = Math.min(dtRaw, 0.1);
    // advance time (6 steps = 30 min per second), steady even if a frame drops
    if (playRef.current) {
      tRef.current = Math.min(last, tRef.current + dt * 6);
      if (tRef.current >= last) { playRef.current = false; onEnd(); }
    }
    const t = tRef.current;
    uT.value = t;
    updateSun(Date.parse(tl.start_utc) + t * tl.step_min * 60000);   // real Sun for the playback time
    sunLight.current?.position.copy(sunVec).multiplyScalar(10);

    const time = state.clock.elapsedTime;
    const viewH = state.size.height;
    at(tl.primary_ecef_km, t, me);
    if (meRef.current) place(meRef.current, me, at(tl.primary_ecef_km, t + 0.2, nxt), camera, viewH, 46, time);
    tl.series.forEach((s, i) => {
      const g = objRefs.current[i];
      if (g) place(g, at(s.ecef_km, t, tmp), at(s.ecef_km, t + 0.2, nxt), camera, viewH, s.norad_id === focus ? 40 : 30, time + i);
    });
    if (hlTagRef.current && hlIdx >= 0) at(tl.series[hlIdx].ecef_km, t, hlTagRef.current.position);
    if (nearRef.current) nearRef.current.visible = t < 1;

    // danger zones: pulse, grow while approaching, flash once at the moment of closest approach
    tcas.forEach((k, i) => {
      const z = zoneRefs.current[i];
      if (!z) return;
      const on = k.s.norad_id === focus;
      const d = Math.abs(t - k.step);
      const approach = d < NEAR_STEPS ? 1 - d / NEAR_STEPS : 0;
      const crossed = (prevT.current < k.step && t >= k.step) || (prevT.current > k.step && t <= k.step);
      if (crossed) flash.current[i] = 1;
      const fl = flash.current[i] ?? 0;
      flash.current[i] = Math.max(0, fl - dt * 1.6);
      const pulse = 1 + (on ? 0.22 : 0.1) * Math.sin(time * (on ? 4.5 : 3) + i);
      const s = pulse * (1 + approach * 1.4 + fl * 1.5);
      z.core.scale.setScalar(s);
      z.ring.scale.setScalar(s * (1 + 0.15 * Math.sin(time * 2 + i)));
      z.ring.quaternion.copy(camera.quaternion);
      const base = (z.glow.userData.base as number) * s * (1 + fl * 0.8);
      z.glow.scale.set(base, base, 1);
      (z.core.material as THREE.MeshBasicMaterial).opacity = (on ? 0.22 : 0.14) + approach * 0.12;
      (z.glow.material as THREE.SpriteMaterial).opacity = (on ? 0.85 : 0.45) * (0.75 + 0.25 * Math.sin(time * 4 + i)) + fl * 0.5;
      const el = tagEls.current[i], ex = extraEls.current[i];
      if (el) {
        el.classList.toggle("here", d < 0.6);
        el.classList.toggle("soon", approach > 0 && d >= 0.6);
      }
      if (ex) {
        const txt = d < 0.6 ? `Closest approach: ${fmtMiss(k.s.miss_distance_km)}`
          : approach > 0 && t < k.step ? `Closest approach in ${mmss(k.step - t, tl.step_min)}` : "";
        if (ex.textContent !== txt) ex.textContent = txt;
      }
    });
    prevT.current = t;

    // dashed line + live separation to the focused object while near its closest approach
    if (hlIdx >= 0 && hlTca && Math.abs(t - hlTca.step) < NEAR_STEPS) {
      at(tl.series[hlIdx].ecef_km, t, tmp);
      const p = dashGeo.getAttribute("position") as THREE.BufferAttribute;
      p.setXYZ(0, me.x, me.y, me.z); p.setXYZ(1, tmp.x, tmp.y, tmp.z); p.needsUpdate = true;
      dashRef.current?.computeLineDistances();
      if (dashRef.current) dashRef.current.visible = true;
      if (sepGroup.current) { sepGroup.current.visible = true; sepGroup.current.position.copy(me).add(tmp).multiplyScalar(0.5); }
      if (sepEl.current) {
        const near0 = Math.abs(t - hlTca.step) < 0.6;
        const txt = near0 ? fmtMiss(hlTca.s.miss_distance_km) : fmtSep(me.distanceTo(tmp) * R);
        if (sepEl.current.textContent !== txt) sepEl.current.textContent = txt;
      }
    } else {
      if (dashRef.current) dashRef.current.visible = false;
      if (sepGroup.current) sepGroup.current.visible = false;
    }

    // camera: smooth fly after a jump, otherwise follow this satellite
    if (controls) {
      const fly = flyRef.current;
      if (fly) {
        const u = Math.min(1, (performance.now() - fly.t0) / 800);
        const e = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
        camera.position.lerpVectors(fly.from, fly.to, e);
        controls.target.lerpVectors(fly.tFrom, me, e);
        if (u >= 1) { flyRef.current = null; followLast.current = me.clone(); }
      } else {
        if (!followLast.current) camera.position.copy(me).multiplyScalar(1.55);
        else camera.position.add(tmp.copy(me).sub(followLast.current));
        controls.target.copy(me);
        followLast.current = (followLast.current ?? new THREE.Vector3()).copy(me);
      }
      controls.update();
    }

    // slider / text: at most 10 updates a second
    uiAcc.current += dt;
    if (uiAcc.current >= 0.1) { uiAcc.current = 0; onTick(t); }
  });

  return (
    <>
      <Stars />
      <ambientLight intensity={0.06} />
      <directionalLight ref={sunLight} intensity={2.6} color="#fff4e6" />
      <hemisphereLight args={["#05070c", "#2f5f9e", 0.9]} />
      <Earth />
      <primitive object={myLine} />
      {otherLines.map((l, i) => <primitive key={`o${i}`} object={l} />)}
      {crossings.map((l, i) => <primitive key={`c${i}`} object={l} />)}
      <Craft name={primaryName} kind={primaryKind} seed={tl.norad_id} color={MINE} gref={(g) => { meRef.current = g; }} />
      {tl.series.map((s, i) => {
        const on = s.norad_id === focus;
        const col = s.recommendation === "MANOEUVRE" || on ? "#ff4d5e" : s.recommendation === "REVIEW REQUIRED" ? AMBER : "#ff7a85";
        return <Craft key={s.norad_id} name={s.name} seed={s.norad_id} color={col} gref={(g) => { objRefs.current[i] = g; }} />;
      })}
      {tcas.map((k, i) => {
        const on = k.s.norad_id === focus;
        const r = Math.max(k.s.miss_distance_km ?? 0, 0) / R;     // true miss radius (tiny) with a visible minimum
        const core = Math.max(r, on ? 0.014 : 0.009);
        return (
          <group key={`tca-${k.s.norad_id}`} position={k.pos}>
            <mesh ref={(m) => { if (m) zoneRefs.current[i] = { ...(zoneRefs.current[i] ?? ({} as never)), core: m }; }}>
              <sphereGeometry args={[core, 24, 16]} />
              <meshBasicMaterial color={k.col} transparent opacity={0.6} depthWrite={false} />
            </mesh>
            <mesh ref={(m) => { if (m) zoneRefs.current[i] = { ...(zoneRefs.current[i] ?? ({} as never)), ring: m }; }}>
              <ringGeometry args={[core * 1.6, core * 1.9, 48]} />
              <meshBasicMaterial color={k.col} transparent opacity={0.9} side={THREE.DoubleSide} depthWrite={false} />
            </mesh>
            <sprite userData={{ base: core * 7 }} ref={(m) => { if (m) zoneRefs.current[i] = { ...(zoneRefs.current[i] ?? ({} as never)), glow: m }; }}>
              <spriteMaterial map={GLOW} color={k.col} transparent opacity={0.7} depthWrite={false} blending={THREE.AdditiveBlending} />
            </sprite>
            <Html center zIndexRange={[20, 0]} style={{ pointerEvents: "none" }}>
              <div ref={(el) => { tagEls.current[i] = el; }} className={`tca-tag ${on ? "on" : ""}`} style={{ borderColor: k.col }}>
                ✕ {k.s.name}<br /><b>{fmtMiss(k.s.miss_distance_km)}</b> · +{((k.step * tl.step_min) / 60).toFixed(1)} h
                <span ref={(el) => { extraEls.current[i] = el; }} className="tca-extra" />
              </div>
            </Html>
          </group>
        );
      })}
      {hlIdx >= 0 && (
        <group ref={hlTagRef}>
          <Html center style={{ pointerEvents: "none" }}><div className="obj-tag">{tl.series[hlIdx].name}</div></Html>
        </group>
      )}
      <lineSegments ref={dashRef as never} geometry={dashGeo} visible={false}>
        <lineDashedMaterial color="#ffffff" dashSize={0.004} gapSize={0.003} transparent opacity={0.9} depthTest={false} />
      </lineSegments>
      <group ref={sepGroup} visible={false}>
        <Html center style={{ pointerEvents: "none" }}><div ref={sepEl} className="sep-tag" /></Html>
      </group>
      <group ref={nearRef}>
        {near.map((p, i) => <mesh key={i} position={p}><sphereGeometry args={[0.004, 8, 6]} /><meshBasicMaterial color="#c8d2e0" /></mesh>)}
      </group>
      <OrbitControls makeDefault enablePan={false} minDistance={0.05} maxDistance={8} />
    </>
  );
});

// ------------------------------------------------------------------------------------------------ view

export function FocusView({ tl, nearest, highlight: picked, jumpTo, primaryName = "", primaryKind }: { tl: Timeline; nearest: Nearest | null; highlight: number | null; jumpTo: number | null; primaryName?: string; primaryKind?: Kind }) {
  const last = tl.primary_ecef_km.length - 1;
  // every closest approach: where it happens (this satellite's position at that moment), with whom, how close, when
  const tcas = useMemo<Tca[]>(() => {
    const stepOf = (iso: string) => (Date.parse(iso) - Date.parse(tl.start_utc)) / 60000 / tl.step_min;
    return tl.series.filter((s) => s.tca_utc && stepOf(s.tca_utc) >= 0 && stepOf(s.tca_utc) <= last)
      .map((s) => ({ s, step: stepOf(s.tca_utc!), pos: at(tl.primary_ecef_km, stepOf(s.tca_utc!)), col: riskCol(s.recommendation) }));
  }, [tl, last]);
  const first = tcas[0];
  const [focus, setFocus] = useState<number | null>(first?.s.norad_id ?? null);
  const tRef = useRef(first ? first.step : 0);
  const [t, setT] = useState(tRef.current);           // UI copy, updated at most 10 times a second
  const playRef = useRef(false);
  const [playing, setPlaying] = useState(false);
  const flyRef = useRef<Fly | null>(null);
  const camRef = useRef<{ camera: THREE.Camera; target: THREE.Vector3 } | null>(null);
  useEffect(() => { if (picked !== null) setFocus(picked); }, [picked]);

  const setTime = (v: number) => { tRef.current = Math.max(0, Math.min(last, v)); setT(tRef.current); };
  const play = (on: boolean) => { playRef.current = on; setPlaying(on); };
  /** Jump to a moment and fly the camera there to frame both objects and the danger zone. */
  const flyTo = (step: number) => {
    setTime(step);
    const c = camRef.current;
    if (!c) return;
    const dest = at(tl.primary_ecef_km, step);
    const out = dest.clone().normalize();
    const side = new THREE.Vector3().crossVectors(out, new THREE.Vector3(0, 1, 0)).normalize();
    flyRef.current = { from: c.camera.position.clone(), to: dest.clone().add(out.multiplyScalar(0.22)).add(side.multiplyScalar(0.12)), tFrom: c.target.clone(), t0: performance.now() };
  };
  useEffect(() => {
    if (jumpTo !== null) { play(false); flyTo(jumpTo); }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jumpTo, last]);

  const near = useMemo(() => (nearest ? nearest.objects.map((o) => toV(o.ecef_km)) : []), [nearest]);
  const onEnd = useMemo(() => () => setPlaying(false), []);
  const onTick = useMemo(() => (v: number) => setT((p) => (Math.abs(p - v) > 1e-3 ? v : p)), []);
  const goTo = (k: Tca) => { play(false); setFocus(k.s.norad_id); flyTo(k.step); };

  const when = new Date(Date.parse(tl.start_utc) + t * tl.step_min * 60000);
  const hl = focus !== null ? tl.series.find((s) => s.norad_id === focus) : null;
  const sepNow = hl ? at(hl.ecef_km, t).distanceTo(at(tl.primary_ecef_km, t)) * R : null;
  const hlTca = hl ? tcas.find((x) => x.s.norad_id === hl.norad_id) : undefined;

  return (
    <div>
      <div className="relative h-[380px] overflow-hidden rounded-lg bg-black/60">
        <Canvas camera={{ fov: 40, near: 0.0005, far: 60 }} dpr={[1, 1.5]} gl={{ antialias: true, toneMapping: THREE.ACESFilmicToneMapping, outputColorSpace: THREE.SRGBColorSpace }}
          onCreated={(s) => { camRef.current = { camera: s.camera, get target() { return ((s.get().controls as unknown as { target?: THREE.Vector3 } | null)?.target) ?? new THREE.Vector3(); } }; }}>
          <Scene tl={tl} tcas={tcas} focus={focus} near={near} primaryName={primaryName} primaryKind={primaryKind} tRef={tRef} playRef={playRef} flyRef={flyRef} onEnd={onEnd} onTick={onTick} />
        </Canvas>
        <div className="pointer-events-none absolute left-3 top-3 text-xs text-ink-2">
          <div><span style={{ color: MINE }}>━</span> this satellite · <span style={{ color: "#ff4d5e" }}>━</span> risky objects · <span style={{ color: RED }}>✕</span> closest approach · <span style={{ color: "#c8d2e0" }}>●</span> nearby now</div>
          {hl && sepNow !== null && (() => {
            const atTca = hlTca && Math.abs(t - hlTca.step) < 0.6;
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
              className={`chip ${k.s.norad_id === focus ? "chip-on" : ""}`} style={{ fontSize: "0.75rem", padding: "0.2rem 0.6rem" }}>
              ✕ {k.s.name} · {fmtMiss(k.s.miss_distance_km)} · +{((k.step * tl.step_min) / 60).toFixed(1)} h
            </button>
          ))}
        </div>
      )}
      <div className="mt-2 flex items-center gap-3">
        <button type="button" className="btn btn-secondary px-3 py-1 text-sm" onClick={() => { if (tRef.current >= last) setTime(0); play(!playRef.current); }}>
          {playing ? "❚❚ Pause" : "▶ Play"}
        </button>
        <input type="range" min={0} max={last} step={0.05} value={t} aria-label="Time from now to 48 hours ahead"
          onChange={(e) => { play(false); setTime(Number(e.target.value)); }} className="flex-1" />
        <span className="tabular w-44 text-right text-xs text-ink-2">+{((t * tl.step_min) / 60).toFixed(1)} h · {when.toISOString().slice(5, 16).replace("T", " ")} UTC</span>
      </div>
    </div>
  );
}
