// Mission-control globe (React Three Fiber): NASA Earth (Blue/Black Marble, real clouds) with a thin limb glow, every tracked object
// as one Points draw call. Positions are real SGP4 states from our API, re-fetched every 20 simulated minutes and moved
// along their orbital planes in the shader in between. Earth-fixed frame: Earth stays still, the Sun moves.
import { OrbitControls } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { anchorAt, EARTH_KM, emit, mc, simNow, sunEcef, useMc, type Anchor, type Catalogue } from "./state";

const REANCHOR_MS = 20 * 60_000;
export const KIND_HEX = ["#1E8FFF", "#8A93A6", "#22D3EE", "#F59E42", "#5B6478", "#FF3B5C"]; // active, dead, rocket, debris, unknown, high risk
export const LAYER_HEX = ["#1E8FFF", "#22D3EE", "#8B5CF6"];

const toScene = (x: number, y: number, z: number, out = new THREE.Vector3()) => out.set(x / EARTH_KM, z / EARTH_KM, -y / EARTH_KM);

// ------------------------------------------------------------------------------------------------ textures

export interface Tex { day: THREE.Texture; night: THREE.Texture; water: THREE.Texture; clouds: THREE.Texture }
const loader = new THREE.TextureLoader();
const load = (u: string, srgb: boolean) => loader.loadAsync(u).then((t) => {
  t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  t.anisotropy = 16; // three clamps this to the GPU maximum
  t.generateMipmaps = true;
  t.minFilter = THREE.LinearMipmapLinearFilter;
  t.wrapS = THREE.RepeatWrapping;
  return t;
});
// NASA Blue Marble (day), Black Marble 2016 (night lights) and Blue Marble cloud cover; all public domain.
let texP: Promise<Tex> | null = null;
export function loadTextures(): Promise<Tex> {
  texP ??= Promise.all([load("/textures/earth_day_2k.jpg", true), load("/textures/earth_night_2k.jpg", true),
    load("/textures/earth_water_2k.png", false), load("/textures/earth_clouds_2k.jpg", false)])
    .then(([day, night, water, clouds]) => ({ day, night, water, clouds }));
  return texP;
}
let hdP: Promise<Tex> | null = null;
/** 4k set, fetched after the first frame; the 2k water mask is reused (it is smooth at any size). */
export function loadHdTextures(): Promise<Tex> {
  hdP ??= Promise.all([loadTextures(), load("/textures/earth_day_4k.jpg", true), load("/textures/earth_night_4k.jpg", true),
    load("/textures/earth_clouds_4k.jpg", false)])
    .then(([lo, day, night, clouds]) => ({ day, night, water: lo.water, clouds }));
  return hdP;
}

// ------------------------------------------------------------------------------------------------ earth

const earthVS = `varying vec2 vUv; varying vec3 vN; varying vec3 vW;
  void main(){ vUv = uv; vN = normalize(mat3(modelMatrix)*normal); vec4 w = modelMatrix*vec4(position,1.); vW = w.xyz; gl_Position = projectionMatrix*viewMatrix*w; }`;

export const sunVec = new THREE.Vector3();
export function updateSun(t: number) {
  const [x, y, z] = sunEcef(t);
  toScene(x * EARTH_KM, y * EARTH_KM, z * EARTH_KM, sunVec).normalize();
}

const cloudSpin = { value: 0 };

export function Earth({ tex, glow }: { tex: Tex; glow: boolean }) {
  const mat = useMemo(() => new THREE.ShaderMaterial({
    uniforms: { uDay: { value: tex.day }, uNight: { value: tex.night }, uWater: { value: tex.water }, uClouds: { value: tex.clouds },
      uSun: { value: sunVec }, uSpin: cloudSpin, uShadow: { value: 1 } },
    vertexShader: earthVS,
    fragmentShader: `uniform sampler2D uDay, uNight, uWater, uClouds; uniform vec3 uSun; uniform float uSpin, uShadow;
      varying vec2 vUv; varying vec3 vN; varying vec3 vW;
      void main(){
        vec3 n = normalize(vN); vec3 v = normalize(cameraPosition - vW);
        float d = dot(n, uSun);
        float day = smoothstep(-0.10, 0.10, d);                       // soft terminator, ~6 degrees each side
        vec3 dayC = texture2D(uDay, vUv).rgb;
        float water = smoothstep(0.38, 0.45, texture2D(uWater, vUv).r);
        dayC = mix(dayC, dayC * vec3(0.78, 0.86, 1.0), water * 0.35);  // deep navy oceans, not glowing blue
        // cloud shadow: clouds sampled a little toward the Sun, darkening the ground under them
        vec2 sh = vec2(uSun.x * n.z - uSun.z * n.x, uSun.y) * 0.0025;
        float cs = texture2D(uClouds, vUv + vec2(uSpin, 0.0) - sh).r * uShadow;
        dayC = mix(vec3(dot(dayC, vec3(0.3, 0.59, 0.11))), dayC, 1.18);
        vec3 lit = dayC * max(d, 0.0) * 1.3 * (1.0 - 0.45 * cs) + dayC * 0.045;   // faint earthshine keeps the night disc readable
        vec3 nightC = texture2D(uNight, vUv).rgb;
        float city = pow(max(nightC.r, max(nightC.g, nightC.b)), 1.4);
        vec3 lights = city * vec3(1.0, 0.8, 0.53) * 2.4 * (1.0 - smoothstep(-0.18, 0.02, d)) * (1.0 - 0.6 * cs);   // warm #ffcc88, darkness only
        vec3 h = normalize(uSun + v);
        float glint = pow(max(dot(n, h), 0.0), 400.0) * 0.3 + pow(max(dot(n, h), 0.0), 60.0) * 0.04;
        vec3 spec = vec3(1.0, 0.96, 0.9) * glint * water * day * (1.0 - cs);
        gl_FragColor = vec4(lit + lights + spec, 1.0);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
  }), [tex]);
  const cloudMat = useMemo(() => new THREE.ShaderMaterial({
    uniforms: { uClouds: { value: tex.clouds }, uSun: { value: sunVec }, uSpin: cloudSpin },
    vertexShader: earthVS,
    fragmentShader: `uniform sampler2D uClouds; uniform vec3 uSun; uniform float uSpin; varying vec2 vUv; varying vec3 vN; varying vec3 vW;
      void main(){
        float c = texture2D(uClouds, vUv + vec2(uSpin, 0.0)).r;
        float d = dot(normalize(vN), uSun);
        float light = smoothstep(-0.12, 0.25, d);
        vec3 col = mix(vec3(0.02), vec3(1.0, 0.98, 0.95) * (0.25 + 0.95 * max(d, 0.0)), light);
        col = mix(col, col * vec3(1.0, 0.72, 0.5), smoothstep(0.25, 0.0, d) * light);   // warm at the terminator
        gl_FragColor = vec4(col, min(c, 1.0) * 0.6);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
    transparent: true, depthWrite: false,
  }), [tex]);
  // thin limb glow: only at the edge, only on the day side, nothing over the disc
  const atm = useMemo(() => new THREE.ShaderMaterial({
    uniforms: { uSun: { value: sunVec } },
    vertexShader: `varying vec3 vN; varying vec3 vW; void main(){ vN = normalize(mat3(modelMatrix)*normal); vec4 w = modelMatrix*vec4(position,1.); vW = w.xyz; gl_Position = projectionMatrix*viewMatrix*w; }`,
    fragmentShader: `uniform vec3 uSun; varying vec3 vN; varying vec3 vW;
      void main(){ vec3 v = normalize(cameraPosition - vW); vec3 n = normalize(vN);
        float edge = 1.0 - abs(dot(v, n));
        float band = smoothstep(0.55, 0.92, edge) * (1.0 - smoothstep(0.96, 1.0, edge));
        float sun = smoothstep(-0.2, 0.35, dot(n, uSun));
        gl_FragColor = vec4(vec3(0.62, 0.78, 1.0), band * sun * 0.35); }`,
    side: THREE.BackSide, transparent: true, depthWrite: false,
  }), []);
  useFrame((_, dt) => { cloudSpin.value = (cloudSpin.value + dt * 0.0008) % 1; mat.uniforms.uShadow.value = glow ? 1 : 0; });
  return (
    <>
      <mesh material={mat}><sphereGeometry args={[1, 192, 96]} /></mesh>
      <mesh material={cloudMat}><sphereGeometry args={[1.006, 128, 64]} /></mesh>
      {glow && <mesh material={atm}><sphereGeometry args={[1.022, 128, 64]} /></mesh>}
    </>
  );
}

function Stars() {
  const geo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    const n = 4000, pos = new Float32Array(n * 3), size = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const v = new THREE.Vector3().randomDirection().multiplyScalar(200 + Math.random() * 200);
      pos.set([v.x, v.y, v.z], i * 3);
      size[i] = Math.pow(Math.random(), 5) * 2.6 + 0.5;
    }
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("aSize", new THREE.BufferAttribute(size, 1));
    return g;
  }, []);
  const mat = useMemo(() => new THREE.ShaderMaterial({
    vertexShader: `attribute float aSize; void main(){ gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.); gl_PointSize = aSize; }`,
    fragmentShader: `void main(){ float d = length(gl_PointCoord-0.5); if(d>0.5) discard; gl_FragColor = vec4(vec3(0.96,0.96,1.0), smoothstep(0.5,0.0,d)*0.75); }`,
    transparent: true, depthWrite: false,
  }), []);
  return <points geometry={geo} material={mat} frustumCulled={false} />;
}

// ------------------------------------------------------------------------------------------------ objects

/** Per-object orbital-plane axis and angular rate from two Earth-fixed positions one step apart. */
function planes(a: Anchor, n: number) {
  const pos = new Float32Array(n * 3), axis = new Float32Array(n * 3), omega = new Float32Array(n), ok = new Uint8Array(n);
  const r = new THREE.Vector3(), r1 = new THREE.Vector3(), v = new THREE.Vector3(), h = new THREE.Vector3();
  for (let j = 0; j < n; j++) {
    const x = a.p0[j * 3], y = a.p0[j * 3 + 1], z = a.p0[j * 3 + 2];
    if (!Number.isFinite(x + y + z) || !Number.isFinite(a.p1[j * 3] + a.p1[j * 3 + 1] + a.p1[j * 3 + 2])) { pos.set([0, 0, 0], j * 3); continue; }
    toScene(x, y, z, r);
    toScene(a.p1[j * 3], a.p1[j * 3 + 1], a.p1[j * 3 + 2], r1);
    v.subVectors(r1, r).divideScalar(a.stepS);
    h.crossVectors(r, v);
    const hl = h.length();
    pos.set([r.x, r.y, r.z], j * 3);
    if (hl > 0) {
      h.divideScalar(hl);
      axis.set([h.x, h.y, h.z], j * 3);
      omega[j] = hl / r.lengthSq();
    } else axis.set([0, 1, 0], j * 3);
    ok[j] = 1;
  }
  return { pos, axis, omega, ok };
}

/** Position of object j at dt seconds after the anchor (same rotation as the shader). */
export function rotateAt(pl: ReturnType<typeof planes>, j: number, dt: number, out: THREE.Vector3): THREE.Vector3 {
  const r = out.set(pl.pos[j * 3], pl.pos[j * 3 + 1], pl.pos[j * 3 + 2]);
  const k = new THREE.Vector3(pl.axis[j * 3], pl.axis[j * 3 + 1], pl.axis[j * 3 + 2]);
  return r.applyAxisAngle(k, pl.omega[j] * dt);
}

function Objects({ cat, anchor, onPick }: { cat: Catalogue; anchor: Anchor; onPick: (id: number | null) => void }) {
  const pl = useMemo(() => planes(anchor, cat.count), [anchor, cat]);
  const geo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pl.pos, 3));
    g.setAttribute("aAxis", new THREE.BufferAttribute(pl.axis, 3));
    g.setAttribute("aOmega", new THREE.BufferAttribute(pl.omega, 1));
    g.setAttribute("aKind", new THREE.BufferAttribute(Float32Array.from(cat.kinds), 1));
    g.setAttribute("aLayer", new THREE.BufferAttribute(Float32Array.from(cat.layers), 1));
    g.setAttribute("aOk", new THREE.BufferAttribute(Float32Array.from(pl.ok), 1));
    g.setAttribute("aRisk", new THREE.BufferAttribute(new Float32Array(cat.count), 1));
    return g;
  }, [pl, cat]);
  const risky = useMc(() => mc.risky);
  useEffect(() => {
    const a = geo.getAttribute("aRisk") as THREE.BufferAttribute;
    for (let i = 0; i < cat.count; i++) a.setX(i, risky.has(cat.ids[i]) ? 1 : 0);
    a.needsUpdate = true;
  }, [geo, risky, cat]);

  const mat = useMemo(() => new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 }, uPx: { value: 800 }, uLayers: { value: new THREE.Vector3(1, 1, 1) }, uKinds: { value: [1, 1, 1, 1, 1, 1] },
      uColors: { value: KIND_HEX.map((h) => new THREE.Color(h)) },
    },
    vertexShader: `attribute vec3 aAxis; attribute float aOmega, aKind, aLayer, aOk, aRisk;
      uniform float uTime, uPx; uniform vec3 uLayers; uniform float uKinds[6]; uniform vec3 uColors[6];
      varying vec3 vC; varying float vA;
      void main(){
        int k = int(aKind + 0.5); int l = int(aLayer + 0.5);
        float show = aOk * (l == 0 ? uLayers.x : l == 1 ? uLayers.y : uLayers.z);
        show *= aRisk > 0.5 ? uKinds[5] : uKinds[k];
        if (show < 0.5) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; return; }
        float a = aOmega * uTime; vec3 r = position; vec3 ax = aAxis;
        vec3 p = r*cos(a) + cross(ax, r)*sin(a) + ax*dot(ax, r)*(1.0 - cos(a));
        vec4 mv = modelViewMatrix * vec4(p, 1.0);
        gl_Position = projectionMatrix * mv;
        float s = aRisk > 0.5 ? 3.2 : 1.0;
        gl_PointSize = clamp(0.0065 * uPx / max(-mv.z, 1e-3) * s, 1.1, 8.0);
        vec3 base = uColors[k]; vC = aRisk > 0.5 ? uColors[5] * 1.3 : mix(vec3(dot(base, vec3(0.3, 0.59, 0.11))), base, 0.45) * 1.1;
        vA = aRisk > 0.5 ? 1.0 : 0.75;
      }`,
    fragmentShader: `varying vec3 vC; varying float vA;
      void main(){ float d = length(gl_PointCoord - 0.5); if (d > 0.5) discard; gl_FragColor = vec4(vC, smoothstep(0.5, 0.15, d) * vA); }`,
    transparent: true, depthWrite: false,
  }), []);

  // faint orbit rings: a few hundred objects across the layers
  const rings = useMemo(() => {
    const seg: number[] = [];
    const r = new THREE.Vector3(), h = new THREE.Vector3();
    let n = 0;
    for (let j = 0; j < cat.count && n < 260; j += 97) {
      if (!pl.ok[j] || !pl.omega[j]) continue;
      n++;
      r.set(pl.pos[j * 3], pl.pos[j * 3 + 1], pl.pos[j * 3 + 2]);
      h.set(pl.axis[j * 3], pl.axis[j * 3 + 1], pl.axis[j * 3 + 2]);
      let prev = r.clone();
      for (let s = 1; s <= 64; s++) {
        const q = r.clone().applyAxisAngle(h, (s / 64) * Math.PI * 2);
        seg.push(prev.x, prev.y, prev.z, q.x, q.y, q.z);
        prev = q;
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(seg, 3));
    return g;
  }, [pl, cat]);
  const ringMat = useMemo(() => new THREE.LineBasicMaterial({ color: "#9aa3b2", transparent: true, opacity: 0.02, depthWrite: false }), []);

  // selection marker + its orbit
  const marker = useRef<THREE.Group>(null);
  const selOrbit = useMemo(() => new THREE.BufferGeometry(), []);
  const selected = useMc(() => mc.selected);
  const selIdx = selected !== null ? cat.index.get(selected) ?? null : null;
  useEffect(() => {
    if (selIdx === null || !pl.ok[selIdx]) return;
    const r = new THREE.Vector3(pl.pos[selIdx * 3], pl.pos[selIdx * 3 + 1], pl.pos[selIdx * 3 + 2]);
    const h = new THREE.Vector3(pl.axis[selIdx * 3], pl.axis[selIdx * 3 + 1], pl.axis[selIdx * 3 + 2]);
    const pts: THREE.Vector3[] = [];
    for (let s = 0; s <= 128; s++) pts.push(r.clone().applyAxisAngle(h, (s / 128) * Math.PI * 2));
    selOrbit.setFromPoints(pts);
  }, [selIdx, pl, selOrbit]);

  const { size, camera, gl } = useThree();
  const tmp = useMemo(() => new THREE.Vector3(), []);
  const camGoal = useRef<THREE.Vector3 | null>(null);
  useFrame(() => {
    const t = simNow();
    updateSun(t);
    const dt = (t - anchor.t0) / 1000;
    mat.uniforms.uTime.value = dt;
    mat.uniforms.uPx.value = size.height / (2 * Math.tan(((camera as THREE.PerspectiveCamera).fov * Math.PI) / 360));
    mat.uniforms.uLayers.value.set(mc.layers[0] ? 1 : 0, mc.layers[1] ? 1 : 0, mc.layers[2] ? 1 : 0);
    mat.uniforms.uKinds.value = mc.kinds.map((k) => (k ? 1 : 0));
    if (marker.current) {
      marker.current.visible = selIdx !== null && !!pl.ok[selIdx];
      if (selIdx !== null && pl.ok[selIdx]) {
        rotateAt(pl, selIdx, dt, tmp);
        marker.current.position.copy(tmp);
        marker.current.quaternion.copy(camera.quaternion);
        if (mc.follow) {
          const goal = tmp.clone().normalize().multiplyScalar(tmp.length() + 3.2);
          camera.position.lerp(goal, 0.08);
          camera.lookAt(0, 0, 0);
        }
      }
    }
    if (camGoal.current) {
      camera.position.lerp(camGoal.current, 0.08);
      if (camera.position.distanceTo(camGoal.current) < 0.01) camGoal.current = null;
    }
  });

  // click a point to select it (nearest visible point on screen within 10 px, not behind Earth)
  useEffect(() => {
    const el = gl.domElement;
    let down: [number, number] | null = null;
    const onDown = (e: PointerEvent) => { down = [e.clientX, e.clientY]; };
    const onUp = (e: PointerEvent) => {
      if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) return;
      const rect = el.getBoundingClientRect();
      const mx = e.clientX - rect.left, my = e.clientY - rect.top;
      const dt = (simNow() - anchor.t0) / 1000;
      const p = new THREE.Vector3(), cam = camera.position;
      let best = -1, bestD = 100;
      for (let j = 0; j < cat.count; j++) {
        if (!pl.ok[j] || !mc.layers[cat.layers[j]] || !(mc.risky.has(cat.ids[j]) ? mc.kinds[5] : mc.kinds[cat.kinds[j]])) continue;
        rotateAt(pl, j, dt, p);
        // hidden behind the Earth?
        const d = p.clone().sub(cam), len = d.length();
        d.divideScalar(len);
        const b = cam.dot(d), c = cam.lengthSq() - 1, disc = b * b - c;
        if (disc > 0 && -b - Math.sqrt(disc) > 0 && -b - Math.sqrt(disc) < len) continue;
        p.project(camera);
        if (p.z > 1) continue;
        const sx = ((p.x + 1) / 2) * rect.width, sy = ((1 - p.y) / 2) * rect.height;
        const dd = (sx - mx) ** 2 + (sy - my) ** 2;
        if (dd < bestD) { bestD = dd; best = j; }
      }
      onPick(best >= 0 ? cat.ids[best] : null);
    };
    el.addEventListener("pointerdown", onDown);
    el.addEventListener("pointerup", onUp);
    return () => { el.removeEventListener("pointerdown", onDown); el.removeEventListener("pointerup", onUp); };
  }, [gl, camera, pl, cat, anchor, onPick]);

  const reset = useMc(() => mc.resetView);
  useEffect(() => { if (reset) { mc.follow = false; camGoal.current = new THREE.Vector3(0, 0.9, 4.2); } }, [reset]);

  return (
    <>
      <lineSegments geometry={rings} material={ringMat} frustumCulled={false} />
      <points geometry={geo} material={mat} frustumCulled={false} />
      <group ref={marker} visible={false}>
        <mesh><ringGeometry args={[0.03, 0.036, 40]} /><meshBasicMaterial color="#FACC15" transparent opacity={0.95} depthTest={false} /></mesh>
        <mesh><circleGeometry args={[0.009, 20]} /><meshBasicMaterial color="#ffffff" depthTest={false} /></mesh>
      </group>
      {selIdx !== null && (
        <line>
          <primitive object={selOrbit} attach="geometry" />
          <lineBasicMaterial color="#FACC15" transparent opacity={0.85} />
        </line>
      )}
    </>
  );
}

function FpsGuard() {
  const acc = useRef({ frames: 0, t: 0, slow: 0, warm: 0 });
  useFrame((_, dt) => {
    const a = acc.current;
    a.frames++;
    a.t += dt;
    a.warm += dt;
    if (a.t >= 0.5) {
      const fps = a.frames / a.t;
      mc.fps = Math.round(fps);
      a.slow = fps < 30 && a.warm > 3 ? a.slow + a.t : 0;
      if (a.slow >= 2 && !mc.lowQuality) { mc.lowQuality = true; emit(); }
      a.frames = 0;
      a.t = 0;
    }
  });
  return null;
}

/** Keeps the anchor (real positions) within 20 simulated minutes of the clock. */
function useAnchor(): Anchor | null {
  const [anchor, setAnchor] = useState<Anchor | null>(null);
  const busy = useRef(false);
  useEffect(() => {
    let alive = true;
    const check = () => {
      const t = simNow();
      if (busy.current || (anchor && Math.abs(t - anchor.t0) < REANCHOR_MS)) return;
      busy.current = true;
      anchorAt(t).then((a) => alive && setAnchor(a)).catch(() => undefined).finally(() => { busy.current = false; });
    };
    check();
    const h = setInterval(check, 500);
    return () => { alive = false; clearInterval(h); };
  }, [anchor]);
  return anchor;
}

export function Globe({ cat, onPick }: { cat: Catalogue; onPick: (id: number | null) => void }) {
  const [tex, setTex] = useState<Tex | null>(null);
  const [hd, setHd] = useState<Tex | null>(null);
  const anchor = useAnchor();
  const low = useMc(() => mc.lowQuality);
  useEffect(() => { loadTextures().then(setTex).catch(() => undefined); }, []);
  useEffect(() => {
    if (!tex || low || hd) return;
    const h = setTimeout(() => loadHdTextures().then(setHd).catch(() => undefined), 1500);   // after the first frames
    return () => clearTimeout(h);
  }, [tex, low, hd]);
  const shown = !low && hd ? hd : tex;
  return (
    <Canvas camera={{ position: [0, 0.9, 4.2], fov: 38, near: 0.01, far: 1000 }} dpr={low ? 1 : [1, 2]} gl={{ antialias: true, alpha: true, toneMapping: THREE.ACESFilmicToneMapping, toneMappingExposure: 1.0, outputColorSpace: THREE.SRGBColorSpace }}
      onCreated={({ gl }) => gl.setClearColor(0x000000, 0)}>
      <Stars />
      {shown && <Earth tex={shown} glow={!low} />}
      {anchor && <Objects cat={cat} anchor={anchor} onPick={onPick} />}
      <OrbitControls makeDefault enablePan={false} minDistance={1.25} maxDistance={14} rotateSpeed={0.5} zoomSpeed={0.7}
        onStart={() => { if (mc.follow) { mc.follow = false; emit(); } }} />
      <FpsGuard />
    </Canvas>
  );
}
