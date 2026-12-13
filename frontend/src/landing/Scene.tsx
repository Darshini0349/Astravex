// The landing page's 3-D scene (React Three Fiber). Earth from NASA imagery (Blue/Black Marble, real clouds, 4k), every tracked object
// as one Points draw call (positions from our SGP4 API, moved on their orbital planes in the shader), a real
// Manoeuvre-level pair dramatised up close, and a camera that follows the page scroll.
import { Html, Line } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Bloom, EffectComposer, ToneMapping, Vignette } from "@react-three/postprocessing";
import { ToneMappingMode } from "postprocessing";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { Lensflare, LensflareElement } from "three/examples/jsm/objects/Lensflare.js";
import { satellite } from "../lib/spacecraft";
import type { Sky, Story } from "./data";
import { EARTH_KM } from "./data";
import { onQuality, story } from "./store";

// ------------------------------------------------------------------------------------------------ assets

interface Assets { day: THREE.Texture; night: THREE.Texture; water: THREE.Texture; clouds: THREE.Texture; glow: THREE.Texture; hex: THREE.Texture; burst: THREE.Texture; nebula: THREE.Texture[] }
let assets: Assets | null = null;

function canvasTexture(size: number, draw: (g: CanvasRenderingContext2D, s: number) => void): THREE.Texture {
  const c = document.createElement("canvas");
  c.width = c.height = size;
  draw(c.getContext("2d")!, size);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

const radial = (stops: [number, string][]) => (g: CanvasRenderingContext2D, s: number) => {
  const gr = g.createRadialGradient(s / 2, s / 2, 0, s / 2, s / 2, s / 2);
  stops.forEach(([o, c]) => gr.addColorStop(o, c));
  g.fillStyle = gr;
  g.fillRect(0, 0, s, s);
};

// a soft hexagonal aperture ghost, and a thin starburst for the Sun
function hexTexture(): THREE.Texture {
  return canvasTexture(128, (g, s) => {
    g.beginPath();
    for (let k = 0; k < 6; k++) { const a = (k / 6) * Math.PI * 2 + Math.PI / 6; g.lineTo(s / 2 + Math.cos(a) * s * 0.42, s / 2 + Math.sin(a) * s * 0.42); }
    g.closePath();
    const gr = g.createRadialGradient(s / 2, s / 2, 0, s / 2, s / 2, s * 0.45);
    gr.addColorStop(0, "rgba(255,255,255,0.35)");
    gr.addColorStop(1, "rgba(255,255,255,0.9)");
    g.fillStyle = gr;
    g.fill();
  });
}
function burstTexture(): THREE.Texture {
  return canvasTexture(512, (g, s) => {
    g.translate(s / 2, s / 2);
    g.globalCompositeOperation = "lighter";
    for (let k = 0; k < 12; k++) {
      g.save();
      g.rotate((k / 12) * Math.PI * 2 + (k % 2) * 0.08);
      const len = s * (k % 3 === 0 ? 0.5 : 0.3);
      const gr = g.createLinearGradient(0, 0, len, 0);
      gr.addColorStop(0, "rgba(255,240,215,0.9)");
      gr.addColorStop(1, "rgba(255,240,215,0)");
      g.fillStyle = gr;
      g.beginPath(); g.moveTo(0, -1.4); g.lineTo(len, 0); g.lineTo(0, 1.4); g.fill();
      g.restore();
    }
  });
}

const prep = (t: THREE.Texture, srgb: boolean) => {
  t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  t.anisotropy = 16; // clamped by three to the GPU maximum
  t.generateMipmaps = true;
  t.minFilter = THREE.LinearMipmapLinearFilter;
  t.wrapS = THREE.RepeatWrapping;
  return t;
};

/** NASA Blue Marble / Black Marble / cloud cover at 4k, fetched after the first frames (high quality only). */
let hdP: Promise<Pick<Assets, "day" | "night" | "clouds">> | null = null;
export function loadHd() {
  const loader = new THREE.TextureLoader();
  hdP ??= Promise.all([loader.loadAsync("/textures/earth_day_4k.jpg"), loader.loadAsync("/textures/earth_night_4k.jpg"), loader.loadAsync("/textures/earth_clouds_4k.jpg")])
    .then(([day, night, clouds]) => ({ day: prep(day, true), night: prep(night, true), clouds: prep(clouds, false) }));
  return hdP;
}

/** Load textures and make the procedural ones; `onStep` reports progress 0 … 1. */
export async function preload(low: boolean, onStep: (f: number) => void): Promise<void> {
  if (assets) return onStep(1);
  const size = low ? "1k" : "2k";
  const loader = new THREE.TextureLoader();
  let done = 0;
  const step = () => onStep(++done / 4);
  const load = (url: string, srgb: boolean) =>
    loader.loadAsync(url).then((t) => {
      prep(t, srgb);
      step();
      return t;
    });
  const [day, night, water, clouds] = await Promise.all([
    load(`/textures/earth_day_${size}.jpg`, true),
    load(`/textures/earth_night_${size}.jpg`, true),
    load(`/textures/earth_water_${size}.png`, false),
    load("/textures/earth_clouds_2k.jpg", false), // real cloud cover (NASA Blue Marble)
  ]);
  assets = {
    day, night, water, clouds,
    hex: hexTexture(),
    burst: burstTexture(),
    glow: canvasTexture(256, radial([[0, "rgba(255,250,235,1)"], [0.12, "rgba(255,235,190,0.9)"], [0.35, "rgba(255,190,120,0.25)"], [1, "rgba(0,0,0,0)"]])),
    nebula: ["rgba(11,79,184,0.55)", "rgba(30,143,255,0.45)", "rgba(34,211,238,0.3)", "rgba(139,92,246,0.22)"].map((c) =>
      canvasTexture(256, radial([[0, c], [0.5, c.replace(/[\d.]+\)$/, "0.12)")], [1, "rgba(0,0,0,0)"]]))),
  };
}

// ------------------------------------------------------------------------------------------------ sun + earth frame

const DEG = Math.PI / 180;
const now = new Date();
const doy = (Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate()) - Date.UTC(now.getUTCFullYear(), 0, 0)) / 86_400_000;
const DECL = 23.44 * DEG * Math.sin((2 * Math.PI * (doy - 81)) / 365);
const SUN_LON = -((now.getUTCHours() + now.getUTCMinutes() / 60 - 12) * 15) * DEG;
const SUN_W = new THREE.Vector3(Math.cos(DECL), Math.sin(DECL), 0).applyAxisAngle(new THREE.Vector3(0, 1, 0), 0.35).normalize(); // world sun direction

/** ECEF (km) → scene units: x→x, z→y, y→−z, one Earth radius = 1. */
const toScene = (x: number, y: number, z: number, out = new THREE.Vector3()) => out.set(x / EARTH_KM, z / EARTH_KM, -y / EARTH_KM);
// Earth's yaw that puts the real sub-solar point under SUN_W, so the day/night line is today's
const SUB_LOCAL = toScene(Math.cos(DECL) * Math.cos(SUN_LON), Math.cos(DECL) * Math.sin(SUN_LON), Math.sin(DECL));
const EARTH_YAW0 = Math.atan2(-SUN_W.z, SUN_W.x) - Math.atan2(-SUB_LOCAL.z, SUB_LOCAL.x);
const EARTH_SPIN = 0.0035; // rad/s, cinematic

const shared = { pair: new THREE.Vector3(), simTime: 0, nearMiss: 0 };

// ------------------------------------------------------------------------------------------------ helpers

const clamp01 = (x: number) => Math.min(1, Math.max(0, x));
const smooth = (a: number, b: number, x: number) => {
  const t = clamp01((x - a) / (b - a));
  return t * t * (3 - 2 * t);
};
const window01 = (x: number, a: number, b: number, c: number, d: number) => smooth(a, b, x) * (1 - smooth(c, d, x));

// ------------------------------------------------------------------------------------------------ camera

interface Key { pos: THREE.Vector3; look: THREE.Vector3 }

function Rig() {
  const { camera, size } = useThree();
  const look = useRef(new THREE.Vector3());
  const tmp = useMemo(() => ({ p: new THREE.Vector3(), l: new THREE.Vector3(), a: new THREE.Vector3(), b: new THREE.Vector3() }), []);
  useEffect(() => {
    const c = camera as THREE.PerspectiveCamera;
    c.fov = size.width / size.height < 1.2 ? 60 : 45;
    c.updateProjectionMatrix();
  }, [camera, size]);

  useFrame((state, dt) => {
    const t = state.clock.elapsedTime;
    const P = shared.pair;
    const r = P.clone().normalize();
    const e = new THREE.Vector3(0, 1, 0).cross(r).normalize();
    const n = r.clone().cross(e);
    const night = SUN_W.clone().multiplyScalar(-1);
    const keys: Key[] = [
      { pos: new THREE.Vector3(Math.sin(t * 0.05) * 4, 6 + Math.cos(t * 0.07) * 2, 78), look: new THREE.Vector3(0, 0, 0) },
      // night side, the Sun about to rise behind the limb
      { pos: night.clone().multiplyScalar(2.9).add(new THREE.Vector3(0, 0.55, 0)).applyAxisAngle(new THREE.Vector3(0, 1, 0), -0.55), look: SUN_W.clone().multiplyScalar(0.55) },
      { pos: P.clone().normalize().multiplyScalar(11).add(new THREE.Vector3(0, 2.5, 0)), look: new THREE.Vector3(0, 0, 0) },
      { pos: P.clone().add(r.clone().multiplyScalar(0.012)).add(e.clone().multiplyScalar(-0.05)).add(n.clone().multiplyScalar(0.018)), look: P.clone() },
      { pos: P.clone().add(r.clone().multiplyScalar(0.02)).add(e.clone().multiplyScalar(-0.035)).add(n.clone().multiplyScalar(-0.04)), look: P.clone().add(e.clone().multiplyScalar(0.006)).add(n.clone().multiplyScalar(0.01)) },
      { pos: new THREE.Vector3(-7, 4, 13), look: new THREE.Vector3(0, 0.6, 0) },
      { pos: new THREE.Vector3(Math.sin(t * 0.08) * 8.5, 3, Math.cos(t * 0.08) * 8.5), look: new THREE.Vector3(0, 0, 0) },
      { pos: new THREE.Vector3(Math.sin(t * 0.05 + 1) * 4.2, 1.1, Math.cos(t * 0.05 + 1) * 4.2), look: new THREE.Vector3(0, 0, 0) },
    ];
    const p = Math.min(Math.max(story.progress, 0), keys.length - 1);
    const i = Math.min(Math.floor(p), keys.length - 2);
    const f = smooth(0, 1, p - i);
    // between far and close keys, ease on a log scale of distance so the zoom feels even
    tmp.a.copy(keys[i].pos);
    tmp.b.copy(keys[i + 1].pos);
    tmp.p.lerpVectors(tmp.a, tmp.b, f);
    const la = keys[i].look, lb = keys[i + 1].look;
    tmp.l.lerpVectors(la, lb, f);
    // mouse parallax, proportional to the distance to what we look at
    const dist = tmp.p.distanceTo(tmp.l);
    const right = new THREE.Vector3().subVectors(tmp.l, tmp.p).cross(camera.up).normalize();
    tmp.p.addScaledVector(right, story.mouseX * dist * 0.04).addScaledVector(camera.up, -story.mouseY * dist * 0.03);
    const k = 1 - Math.exp(-dt * 3.2);
    camera.position.lerp(tmp.p, k);
    look.current.lerp(tmp.l, k);
    camera.lookAt(look.current);
    const c = camera as THREE.PerspectiveCamera;
    const near = Math.max(0.0015, Math.min(0.5, dist * 0.02));
    if (Math.abs(c.near - near) / near > 0.2) {
      c.near = near;
      c.updateProjectionMatrix();
    }
    shared.nearMiss = window01(story.progress, 2.4, 3.0, 4.6, 5.0);
  });
  return null;
}

// ------------------------------------------------------------------------------------------------ space

const MW_AXIS = new THREE.Vector3(0.35, 0.85, -0.4).normalize();

function Stars({ count }: { count: number }) {
  const geo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    const pos = new Float32Array(count * 3), size = new Float32Array(count), tint = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      const v = new THREE.Vector3().randomDirection();
      const band = i % 5 < 2; // about 40% of stars crowd a tilted plane: the Milky Way
      if (band) v.applyAxisAngle(MW_AXIS, 0).sub(MW_AXIS.clone().multiplyScalar(v.dot(MW_AXIS) * (1 - 0.12 * Math.random()))).normalize();
      v.multiplyScalar(i % 3 === 0 ? 90 + Math.random() * 60 : 300 + Math.random() * 300);
      pos.set([v.x, v.y, v.z], i * 3);
      size[i] = band ? 0.5 + Math.random() * 0.5 : Math.pow(Math.random(), 5) * 1.5 + 0.5;
      const r = Math.random();
      tint[i] = r < 0.1 ? 0 : r < 0.18 ? 1 : 0.5; // blue-white, orange, white
    }
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("aSize", new THREE.BufferAttribute(size, 1));
    g.setAttribute("aTint", new THREE.BufferAttribute(tint, 1));
    return g;
  }, [count]);
  const mat = useMemo(() => new THREE.ShaderMaterial({
    uniforms: { uTime: { value: 0 }, uPx: { value: 1 } },
    vertexShader: `attribute float aSize; attribute float aTint; uniform float uTime; uniform float uPx; varying vec3 vC; varying float vA;
      void main(){ vec4 mv = modelViewMatrix*vec4(position,1.); gl_Position = projectionMatrix*mv;
        float tw = 0.9 + 0.1*sin(uTime*(0.6+aSize*2.3) + position.x);
        gl_PointSize = aSize*uPx; vA = tw * (0.35 + 0.4*aSize);
        vC = aTint < 0.25 ? vec3(0.78,0.86,1.0) : aTint > 0.75 ? vec3(1.0,0.8,0.6) : vec3(1.0,0.98,0.95); }`,
    fragmentShader: `varying vec3 vC; varying float vA; void main(){ float d = length(gl_PointCoord-0.5); if(d>0.5) discard;
        gl_FragColor = vec4(vC*1.3, smoothstep(0.5,0.1,d)*vA); }`,
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  }), []);
  const { gl } = useThree();
  useFrame((s) => {
    mat.uniforms.uTime.value = s.clock.elapsedTime;
    mat.uniforms.uPx.value = gl.getPixelRatio();
  });
  return <points geometry={geo} material={mat} frustumCulled={false} />;
}

function Nebula() {
  const group = useRef<THREE.Group>(null);
  const sprites = useMemo(() => assets!.nebula.map((tex, i) => {
    const m = new THREE.SpriteMaterial({ map: tex, blending: THREE.AdditiveBlending, depthWrite: false, transparent: true, opacity: 0.1 });
    const s = new THREE.Sprite(m);
    const dir = new THREE.Vector3(Math.cos(i * 1.7 + 0.4), Math.sin(i * 0.9) * 0.5 - 0.1, Math.sin(i * 1.7 + 0.4) - 0.6).normalize();
    s.position.copy(dir.multiplyScalar(420));
    s.scale.setScalar(380 + i * 60);
    return s;
  }), []);
  useFrame((st) => {
    sprites.forEach((s, i) => ((s.material as THREE.SpriteMaterial).rotation = st.clock.elapsedTime * 0.004 * (i % 2 ? 1 : -1)));
    if (group.current) group.current.rotation.y = st.clock.elapsedTime * 0.002;
  });
  return <group ref={group}>{sprites.map((s, i) => <primitive key={i} object={s} />)}</group>;
}

function Sun() {
  const { scene, camera } = useThree();
  const burst = useRef<THREE.Sprite>(null);
  useEffect(() => {
    const flare = new Lensflare();
    const a = assets!;
    flare.addElement(new LensflareElement(a.glow, 380, 0, new THREE.Color(1, 0.95, 0.86)));
    flare.addElement(new LensflareElement(a.hex, 34, 0.55, new THREE.Color(0.07, 0.07, 0.06)));
    flare.addElement(new LensflareElement(a.hex, 22, 0.8, new THREE.Color(0.06, 0.05, 0.04)));
    flare.position.copy(SUN_W).multiplyScalar(900);
    scene.add(flare);
    return () => {
      scene.remove(flare);
      flare.dispose();
    };
  }, [scene]);
  const toSun = useMemo(() => new THREE.Vector3(), []);
  useFrame((s) => {
    if (!burst.current) return;
    // starburst while the Sun sits just past the Earth's limb, as seen from the camera (sunrise)
    const cam = camera.position;
    toSun.copy(SUN_W).multiplyScalar(900).sub(cam).normalize();
    const b = -cam.dot(toSun), c = cam.lengthSq() - 1.02;
    const graze = b > 0 ? Math.sqrt(Math.max(0, b * b - c)) / Math.max(b, 1e-3) : 1; // 0 when the line of sight skims the limb
    const k = 1 - smooth(0.0, 0.35, graze);
    const m = burst.current.material as THREE.SpriteMaterial;
    m.opacity = 0.12 + 0.45 * k;
    m.rotation = s.clock.elapsedTime * 0.02;
    burst.current.scale.setScalar(170 + 110 * k);
  });
  return (
    <>
      <directionalLight position={SUN_W.clone().multiplyScalar(10)} intensity={3.2} color="#fff4e6" />
      <ambientLight intensity={0.05} />
      <sprite position={SUN_W.clone().multiplyScalar(900)} scale={150}>
        <spriteMaterial map={assets!.glow} blending={THREE.AdditiveBlending} depthWrite={false} transparent color="#fff2dc" />
      </sprite>
      <sprite ref={burst} position={SUN_W.clone().multiplyScalar(899)} scale={300}>
        <spriteMaterial map={assets!.burst} blending={THREE.AdditiveBlending} depthWrite={false} transparent opacity={0.3} color="#fff0d8" />
      </sprite>
    </>
  );
}

// ------------------------------------------------------------------------------------------------ earth

const earthVS = `varying vec2 vUv; varying vec3 vN; varying vec3 vW;
  void main(){ vUv = uv; vN = normalize(mat3(modelMatrix)*normal); vec4 w = modelMatrix*vec4(position,1.); vW = w.xyz; gl_Position = projectionMatrix*viewMatrix*w; }`;

function Earth() {
  const a = assets!;
  const mat = useMemo(() => new THREE.ShaderMaterial({
    uniforms: { uDay: { value: a.day }, uNight: { value: a.night }, uWater: { value: a.water }, uClouds: { value: a.clouds }, uSun: { value: SUN_W }, uShift: { value: 0 } },
    vertexShader: earthVS,
    fragmentShader: `uniform sampler2D uDay, uNight, uWater, uClouds; uniform vec3 uSun; uniform float uShift;
      varying vec2 vUv; varying vec3 vN; varying vec3 vW;
      void main(){
        vec3 n = normalize(vN); vec3 v = normalize(cameraPosition - vW);
        float d = dot(n, uSun);
        float day = smoothstep(-0.10, 0.10, d);                         // soft terminator, ~6 degrees
        vec3 dayC = texture2D(uDay, vUv).rgb;
        float water = smoothstep(0.38, 0.45, texture2D(uWater, vUv).r);
        dayC = mix(dayC, dayC * vec3(0.78, 0.86, 1.0), water * 0.35);    // deep navy oceans
        dayC = mix(vec3(dot(dayC, vec3(0.3, 0.59, 0.11))), dayC, 1.15);
        vec3 nightC = texture2D(uNight, vUv).rgb;
        float cl = texture2D(uClouds, vUv + vec2(uShift, 0.)).r;
        float cs = texture2D(uClouds, vUv + vec2(uShift + 0.0015, 0.0008)).r;   // faint cloud shadow, offset
        vec3 lit = dayC * max(d, 0.0) * 1.3 * (1.0 - 0.4 * cs) + dayC * 0.04;    // + faint earthshine
        float city = pow(max(nightC.r, max(nightC.g, nightC.b)), 1.4);
        vec3 lights = city * vec3(1.0, 0.8, 0.53) * 2.6 * (1.0 - smoothstep(-0.18, 0.02, d)) * (1.0 - 0.65 * cl);  // warm #ffcc88
        vec3 h = normalize(uSun + v);
        float nh = max(dot(n, h), 0.0);
        float spec = (pow(nh, 400.0) * 0.4 + pow(nh, 60.0) * 0.05) * water * day * (1.0 - cl);
        vec3 col = lit + lights + spec * vec3(1.0, 0.95, 0.88);
        gl_FragColor = vec4(col, 1.0);
        #include <colorspace_fragment>
      }`,
  }), [a]);
  const cloudMat = useMemo(() => new THREE.ShaderMaterial({
    uniforms: { uClouds: { value: a.clouds }, uSun: { value: SUN_W } },
    vertexShader: earthVS,
    fragmentShader: `uniform sampler2D uClouds; uniform vec3 uSun; varying vec2 vUv; varying vec3 vN; varying vec3 vW;
      void main(){ float c = texture2D(uClouds, vUv).r; float d = dot(normalize(vN), uSun);
        float light = smoothstep(-0.12, 0.25, d);
        vec3 col = mix(vec3(0.015), vec3(1.0, 0.98, 0.95) * (0.2 + 0.95 * max(d, 0.0)), light);
        col = mix(col, col * vec3(1.0, 0.7, 0.48), smoothstep(0.25, 0.0, d) * light);   // warm at sunrise
        gl_FragColor = vec4(col, min(c, 1.0) * 0.85);
        #include <colorspace_fragment>
      }`,
    transparent: true, depthWrite: false,
  }), [a]);
  const clouds = useRef<THREE.Mesh>(null);
  // swap in the 4k NASA maps after the first frames (high quality only); 2k stays the fallback
  useEffect(() => {
    if (story.quality === "low") return;
    let alive = true;
    const h = setTimeout(() => loadHd().then((hd) => {
      if (!alive || story.quality === "low") return;
      mat.uniforms.uDay.value = hd.day;
      mat.uniforms.uNight.value = hd.night;
      mat.uniforms.uClouds.value = hd.clouds;
      cloudMat.uniforms.uClouds.value = hd.clouds;
    }).catch(() => undefined), 1500);
    return () => { alive = false; clearTimeout(h); };
  }, [mat, cloudMat]);
  useFrame((s) => {
    const shift = s.clock.elapsedTime * 0.0016;
    mat.uniforms.uShift.value = -shift / (2 * Math.PI);
    if (clouds.current) clouds.current.rotation.y = shift;
  });
  return (
    <>
      <mesh material={mat}><sphereGeometry args={[1, 192, 96]} /></mesh>
      <mesh ref={clouds} material={cloudMat}><sphereGeometry args={[1.006, 160, 80]} /></mesh>
    </>
  );
}

function Atmosphere() {
  const mat = useMemo(() => new THREE.ShaderMaterial({
    uniforms: { uSun: { value: SUN_W } },
    vertexShader: `varying vec3 vN; varying vec3 vW; void main(){ vN = normalize(mat3(modelMatrix)*normal); vec4 w = modelMatrix*vec4(position,1.); vW = w.xyz; gl_Position = projectionMatrix*viewMatrix*w; }`,
    fragmentShader: `uniform vec3 uSun; varying vec3 vN; varying vec3 vW;
      void main(){ vec3 v = normalize(cameraPosition - vW); vec3 n = normalize(vN);
        float edge = 1.0 - abs(dot(v, n));
        float band = smoothstep(0.6, 0.93, edge) * (1.0 - smoothstep(0.965, 1.0, edge));
        float d = dot(n, uSun);
        float lit = smoothstep(-0.22, 0.2, d);
        float dusk = exp(-pow(d / 0.09, 2.0));                      // a thin orange line where the Sun is rising
        vec3 col = mix(vec3(1.0, 0.52, 0.22), vec3(0.66, 0.8, 1.0), smoothstep(-0.02, 0.25, d));
        float a = band * max(lit * 0.32, dusk * 0.35);
        gl_FragColor = vec4(col, a); }`,
    side: THREE.BackSide, transparent: true, depthWrite: false,
  }), []);
  return <mesh material={mat}><sphereGeometry args={[1.022, 160, 80]} /></mesh>;
}

// ------------------------------------------------------------------------------------------------ the debris cloud

const KIND_RGB = [[0.3, 0.62, 1.0], [0.62, 0.66, 0.74], [1.0, 0.58, 0.2], [0.65, 0.55, 0.98], [0.5, 0.52, 0.58]];

function Debris({ sky, low }: { sky: Sky; low: boolean }) {
  const { geo, ring } = useMemo(() => {
    const n = sky.count;
    const order = Array.from({ length: n }, (_, i) => i);
    for (let i = n - 1; i > 0; i--) { // shuffled, so a draw range is a random sample
      const j = Math.floor(Math.random() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }
    const pos = new Float32Array(n * 3), axis = new Float32Array(n * 3), omega = new Float32Array(n), kind = new Float32Array(n), delay = new Float32Array(n);
    const r = new THREE.Vector3(), r1 = new THREE.Vector3(), v = new THREE.Vector3(), h = new THREE.Vector3();
    const trails: number[] = [];
    let kept = 0, rings = 0;
    for (const j of order) {
      const x0 = sky.p0[j * 3], y0 = sky.p0[j * 3 + 1], z0 = sky.p0[j * 3 + 2];
      if (!Number.isFinite(x0 + y0 + z0)) continue;
      toScene(x0, y0, z0, r);
      toScene(sky.p1[j * 3], sky.p1[j * 3 + 1], sky.p1[j * 3 + 2], r1);
      v.subVectors(r1, r).divideScalar(sky.stepS);
      h.crossVectors(r, v);
      const len2 = r.lengthSq();
      const w = Number.isFinite(h.length()) && h.length() > 0 ? h.length() / len2 : 0;
      h.normalize();
      pos.set([r.x, r.y, r.z], kept * 3);
      axis.set([h.x, h.y, h.z], kept * 3);
      omega[kept] = w;
      kind[kept] = sky.kinds[j];
      delay[kept] = Math.random() * 0.7 + (sky.kinds[j] === 3 ? 0.25 : 0);
      if (sky.kinds[j] === 0 && rings < 320 && len2 < 1.6 * 1.6 && w > 0) { // a few hundred LEO satellites get an orbit trail
        rings++;
        const seg = 72;
        let prev = r.clone();
        for (let s = 1; s <= seg; s++) {
          const q = r.clone().applyAxisAngle(h, (s / seg) * Math.PI * 2);
          trails.push(prev.x, prev.y, prev.z, q.x, q.y, q.z);
          prev = q;
        }
      }
      kept++;
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos.subarray(0, kept * 3), 3));
    g.setAttribute("aAxis", new THREE.BufferAttribute(axis.subarray(0, kept * 3), 3));
    g.setAttribute("aOmega", new THREE.BufferAttribute(omega.subarray(0, kept), 1));
    g.setAttribute("aKind", new THREE.BufferAttribute(kind.subarray(0, kept), 1));
    g.setAttribute("aDelay", new THREE.BufferAttribute(delay.subarray(0, kept), 1));
    const tg = new THREE.BufferGeometry();
    tg.setAttribute("position", new THREE.Float32BufferAttribute(trails, 3));
    return { geo: g, ring: tg };
  }, [sky]);

  useEffect(() => {
    const n = geo.getAttribute("position").count;
    geo.setDrawRange(0, low ? Math.ceil(n / 3) : n);
  }, [geo, low]);

  const mat = useMemo(() => new THREE.ShaderMaterial({
    uniforms: { uTime: { value: 0 }, uReveal: { value: -1 }, uVis: { value: 0 }, uPx: { value: 800 }, uColors: { value: KIND_RGB.map((c) => new THREE.Vector3(...c)) } },
    vertexShader: `attribute vec3 aAxis; attribute float aOmega; attribute float aKind; attribute float aDelay;
      uniform float uTime, uReveal, uPx; uniform vec3 uColors[5]; varying vec3 vC; varying float vA;
      void main(){
        float a = aOmega * uTime; vec3 r = position; vec3 k = aAxis;
        vec3 p = r*cos(a) + cross(k, r)*sin(a) + k*dot(k, r)*(1.0 - cos(a));
        float m = clamp((uReveal - aDelay) / 0.35, 0.0, 1.0);
        float e = 1.0 - pow(1.0 - m, 3.0);
        p *= 1.0 + (1.0 - e) * 0.9;
        vec4 mv = modelViewMatrix * vec4(p, 1.0);
        gl_Position = projectionMatrix * mv;
        float flash = 4.0 * m * (1.0 - m);
        gl_PointSize = clamp(0.0075 * uPx / max(-mv.z, 1e-3) * (1.0 + flash*2.0), 1.3, 7.0);
        vC = uColors[int(aKind + 0.5)] * (1.25 + flash*2.5);
        vA = e;
      }`,
    fragmentShader: `uniform float uVis; varying vec3 vC; varying float vA;
      void main(){ float d = length(gl_PointCoord - 0.5); if (d > 0.5) discard; gl_FragColor = vec4(vC, smoothstep(0.5, 0.05, d) * vA * uVis); }`,
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  }), []);
  const trailMat = useMemo(() => new THREE.LineBasicMaterial({ color: "#3d8bff", transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false }), []);
  const { size, camera } = useThree();

  useFrame((s, dt) => {
    // time runs 40x faster to show the motion, and slows down for the near miss
    shared.simTime += dt * (40 - 37 * shared.nearMiss);
    const vis = smooth(1.55, 2.0, story.progress);
    if (vis > 0 && story.revealAt < 0) story.revealAt = s.clock.elapsedTime;
    mat.uniforms.uTime.value = shared.simTime;
    mat.uniforms.uReveal.value = story.revealAt < 0 ? -1 : (s.clock.elapsedTime - story.revealAt) / 2.2;
    mat.uniforms.uVis.value = Math.max(vis, story.revealAt < 0 ? 0 : 0.35) * (1 - 0.6 * shared.nearMiss);
    mat.uniforms.uPx.value = size.height / (2 * Math.tan(((camera as THREE.PerspectiveCamera).fov * DEG) / 2));
    trailMat.opacity = 0.16 * smooth(0.4, 1.4, mat.uniforms.uReveal.value) * vis * (1 - shared.nearMiss);
  });
  return (
    <>
      <points geometry={geo} material={mat} frustumCulled={false} />
      <lineSegments geometry={ring} material={trailMat} frustumCulled={false} />
    </>
  );
}

function EarthSystem({ sky, low }: { sky: Sky; low: boolean }) {
  const g = useRef<THREE.Group>(null);
  useFrame((s) => {
    if (g.current) g.current.rotation.y = EARTH_YAW0 + s.clock.elapsedTime * EARTH_SPIN;
  });
  return (
    <group ref={g}>
      <Earth />
      <Debris sky={sky} low={low} />
    </group>
  );
}

// ------------------------------------------------------------------------------------------------ the near miss

type LineRef = { geometry: { setPositions: (p: number[]) => void }; material: { dashOffset: number; color: THREE.Color; opacity: number } };

function NearMiss({ names }: { names: [string, string] }) {
  const satA = useMemo(() => satellite(names[0]), [names]);
  const satB = useMemo(() => satellite(names[1]), [names]);
  const ring = useRef<THREE.Mesh>(null);
  const link = useRef<LineRef>(null);
  const arc = useRef<LineRef>(null);
  const group = useRef<THREE.Group>(null);
  const { camera } = useThree();
  const red = useMemo(() => new THREE.Color("#FBBF24"), []);
  const green = useMemo(() => new THREE.Color("#2dff8a"), []);

  useFrame((s) => {
    const t = s.clock.elapsedTime;
    const P = shared.pair, rr = P.clone().normalize();
    const e = new THREE.Vector3(0, 1, 0).cross(rr).normalize(), n = rr.clone().cross(e);
    const dirA = e.clone(), dirB = e.clone().applyAxisAngle(rr, 2.2);
    const p = story.progress;
    const vis = window01(p, 2.3, 2.8, 4.7, 5.1);
    if (group.current) group.current.visible = vis > 0.01;
    if (vis <= 0.01) return;
    // approach in chapter 4 (time slows), hold at closest approach in chapter 5 while B dodges
    const k = 0.045 * (1 - smooth(2.4, 3.6, p)) + 0.0035 + 0.0009 * Math.sin(t * 0.7);
    const miss = n.clone().multiplyScalar(0.0022); // drawn far larger than 31 m so the models do not overlap
    const dodge = smooth(4.0, 4.6, p);
    const A = P.clone().addScaledVector(dirA, -k);
    const Bpath = P.clone().add(miss).addScaledVector(dirB, -k);
    const B = Bpath.clone().addScaledVector(rr, dodge * 0.006);
    satA.position.copy(A);
    satB.position.copy(B);
    satA.lookAt(A.clone().add(dirA));
    satB.lookAt(B.clone().add(dirB));
    satA.rotateY(Math.PI / 2);
    satB.rotateY(Math.PI / 2);
    satA.rotateX(Math.sin(t * 0.21) * 0.08);
    satB.rotateZ(Math.sin(t * 0.17 + 1) * 0.1);
    const pulse = 1 + 0.18 * Math.sin(t * 7);
    if (ring.current) {
      ring.current.position.copy(A.clone().add(B).multiplyScalar(0.5));
      ring.current.quaternion.copy(camera.quaternion);
      ring.current.scale.setScalar(0.0055 * (1 + 0.06 * (pulse - 1)) * (0.6 + 0.4 * vis));
      const m = ring.current.material as THREE.MeshBasicMaterial;
      m.color.copy(red).lerp(green, dodge);
      m.opacity = vis * (0.85 + 0.15 * Math.sin(t * 5));
    }
    if (link.current) {
      link.current.geometry.setPositions([A.x, A.y, A.z, B.x, B.y, B.z]);
      link.current.material.dashOffset = -t * 0.02;
      link.current.material.color.copy(red).lerp(green, dodge);
      link.current.material.opacity = vis;
    }
    if (arc.current) {
      const pts: number[] = [];
      for (let i = 0; i <= 24; i++) {
        const u = i / 24, kk = k - u * 0.02;
        const q = P.clone().add(miss).addScaledVector(dirB, -kk).addScaledVector(rr, 0.006 * Math.sin(Math.min(1, u * 1.6) * Math.PI / 2) * dodge + (1 - dodge) * 0);
        pts.push(q.x, q.y, q.z);
      }
      arc.current.geometry.setPositions(pts);
      arc.current.material.opacity = dodge * vis;
    }
  });
  return (
    <group ref={group} visible={false}>
      <primitive object={satA} />
      <primitive object={satB} />
      <hemisphereLight args={["#0a0f18", "#3b6fb8", 1.6]} />
      <directionalLight position={SUN_W.clone().multiplyScalar(-10).add(new THREE.Vector3(0, 4, 0))} intensity={0.35} color="#9ab8e6" />
      <mesh ref={ring}>
        <ringGeometry args={[0.975, 1, 128]} />
        <meshBasicMaterial color="#FBBF24" transparent depthWrite={false} depthTest={false} side={THREE.DoubleSide} toneMapped={false} />
      </mesh>
      <Line ref={link as never} points={[[0, 0, 0], [0, 0, 1e-4]]} color="#FBBF24" lineWidth={1.6} dashed dashSize={0.0006} gapSize={0.0004} transparent toneMapped={false} />
      <Line ref={arc as never} points={Array.from({ length: 25 }, () => [0, 0, 0] as [number, number, number])} color="#2dff8a" lineWidth={2.4} transparent opacity={0} toneMapped={false} />
    </group>
  );
}

// ------------------------------------------------------------------------------------------------ how it works: holo cards

const CARDS = [
  { title: "TRACK", text: "Every tracked object, propagated with SGP4 from live Space-Track data." },
  { title: "PREDICT", text: "LightGBM forecasts the risk 2 days ahead, with a 90% range and reasons." },
  { title: "ALERT", text: "Manoeuvre-level approaches reach the dashboard and Telegram within minutes." },
];

function HoloCards() {
  const g = useRef<THREE.Group>(null);
  const beam = useRef<LineRef>(null);
  const [on, setOn] = useState(false);
  useFrame((s) => {
    const vis = window01(story.progress, 5.55, 5.85, 6.45, 6.75);
    if (vis > 0.05 !== on) setOn(vis > 0.05);
    if (g.current) g.current.rotation.y = s.clock.elapsedTime * 0.12;
    if (beam.current) {
      beam.current.material.dashOffset = -s.clock.elapsedTime * 0.6;
      beam.current.material.opacity = vis;
    }
  });
  const anchors = CARDS.map((_, i) => {
    const a = (i / CARDS.length) * Math.PI * 2;
    return new THREE.Vector3(Math.cos(a) * 2.7, 0.35 * Math.sin(a * 2), Math.sin(a) * 2.7);
  });
  return (
    <group ref={g}>
      <Line ref={beam as never} points={[...anchors, anchors[0]].map((v) => v.toArray() as [number, number, number])} color="#53d1ff" lineWidth={1.4} dashed dashSize={0.25} gapSize={0.18} transparent opacity={0} toneMapped={false} />
      {anchors.map((v, i) => (
        <group key={i} position={v}>
          <mesh><sphereGeometry args={[0.04, 12, 12]} /><meshBasicMaterial color="#53d1ff" toneMapped={false} /></mesh>
          {on && (
            <Html center zIndexRange={[20, 10]} style={{ pointerEvents: "none" }}>
              <div className="holo-card"><span className="holo-step">{i + 1}</span><b>{CARDS[i].title}</b><p>{CARDS[i].text}</p></div>
            </Html>
          )}
        </group>
      ))}
    </group>
  );
}

// ------------------------------------------------------------------------------------------------ performance

function FpsMonitor({ onSlow }: { onSlow: () => void }) {
  const acc = useRef({ frames: 0, time: 0, slow: 0, warm: 0 });
  useFrame((_, dt) => {
    const a = acc.current;
    a.frames++;
    a.time += dt;
    a.warm += dt;
    if (a.time < 0.5) return;
    const fps = a.frames / a.time;
    story.fps = Math.round(fps);
    const ch = Math.round(story.progress);
    (story.fpsByChapter[ch] ??= []).push(story.fps);
    a.slow = a.warm > 3 && fps < 30 ? a.slow + a.time : 0;
    if (a.slow >= 2 && story.quality === "high") onSlow();
    a.frames = 0;
    a.time = 0;
  });
  return null;
}

// ------------------------------------------------------------------------------------------------ scene

export default function Scene({ sky, st, onSlow }: { sky: Sky; st: Story; onSlow: () => void }) {
  const [low, setLow] = useState(story.quality === "low");
  useEffect(() => onQuality(() => setLow(story.quality === "low")), []);
  // where the real pair is dramatised: over the Earth on the side the camera comes from, at the pair's real altitude
  useMemo(() => {
    const alt = st.pair.orbit_1 ? (st.pair.orbit_1.perigee_km + st.pair.orbit_1.apogee_km) / 2 : 550;
    shared.pair.set(0.42, 0.33, 0.85).normalize().multiplyScalar(1 + alt / EARTH_KM);
  }, [st]);
  return (
    <Canvas
      dpr={low ? 1 : [1, 1.75]}
      gl={{ antialias: false, powerPreference: "high-performance", stencil: false }}
      camera={{ fov: 45, near: 0.5, far: 2500, position: [0, 6, 78] }}
      onCreated={({ gl }) => gl.setClearColor("#02030a")}
    >
      <Rig />
      <Stars count={low ? 2500 : 7000} />
      <Nebula />
      <Sun />
      <EarthSystem sky={sky} low={low} />
      <Atmosphere />
      <NearMiss names={[st.pair.name_1 ?? "", st.pair.name_2 ?? ""]} />
      <HoloCards />
      <FpsMonitor onSlow={onSlow} />
      <EffectComposer multisampling={low ? 0 : 4} enableNormalPass={false}>
        <Bloom mipmapBlur intensity={0.6} luminanceThreshold={0.75} luminanceSmoothing={0.2} />
        <ToneMapping mode={ToneMappingMode.ACES_FILMIC} />
        <Vignette offset={0.32} darkness={0.5} />
      </EffectComposer>
    </Canvas>
  );
}
