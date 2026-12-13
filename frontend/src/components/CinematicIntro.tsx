// ASTRAVEX home hero: a slowly turning, photorealistic Earth (NASA Blue Marble by day, Black Marble city lights by
// night, procedural clouds, Cesium's atmosphere and real sunlight) with detailed satellites on thin blue orbits, a
// gentle cinematic camera orbit and zoom, and a predicted close approach marked in amber. Loops without an end.
// Illustrative: satellites and their altitudes are drawn far larger than life so they read at this scale.
import * as Cesium from "cesium";
import "cesium/Build/Cesium/Widgets/widgets.css";
import { useEffect, useRef, useState } from "react";

const EARTH_WARP = 150; // Earth turns 150x faster than real (one turn in ~9.6 min)
const SAT_SPEED = 0.075; // rad/s along the orbit at the lowest altitude (slower further out, as Kepler says)
const CAM_DIST_KM = 25500;

type V = Cesium.Cartesian3;
const C3 = Cesium.Cartesian3;
const add = (a: V, b: V) => C3.add(a, b, new C3());
const mul = (a: V, k: number) => C3.multiplyByScalar(a, k, new C3());
const unit = (a: V) => C3.normalize(a, new C3());
const cross = (a: V, b: V) => C3.cross(a, b, new C3());

function rng(seed: number) {
  return () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
}

type Part = [Cesium.Geometry | Cesium.CylinderGeometry | Cesium.BoxGeometry, [number, number, number], string, Cesium.Matrix3?];
const VF = Cesium.PerInstanceColorAppearance.VERTEX_FORMAT;
const boxG = (dx: number, dy: number, dz: number) => Cesium.BoxGeometry.fromDimensions({ dimensions: new C3(dx, dy, dz), vertexFormat: VF });
const cylG = (len: number, top: number, bottom: number, slices = 40) => new Cesium.CylinderGeometry({ length: len, topRadius: top, bottomRadius: bottom, slices, vertexFormat: VF });
const ROT_X90 = Cesium.Matrix3.fromRotationX(Math.PI / 2);
const ROT_Y90 = Cesium.Matrix3.fromRotationY(Math.PI / 2);

function primitiveOf(parts: Part[]): Cesium.Primitive {
  return new Cesium.Primitive({
    geometryInstances: parts.map(([g, at, css, rotm]) => new Cesium.GeometryInstance({
      geometry: g as Cesium.BoxGeometry,
      modelMatrix: Cesium.Matrix4.fromRotationTranslation(rotm ?? Cesium.Matrix3.IDENTITY, new C3(...at)),
      attributes: { color: Cesium.ColorGeometryInstanceAttribute.fromColor(Cesium.Color.fromCssColorString(css)) },
    })),
    appearance: new Cesium.PerInstanceColorAppearance({ flat: false, closed: true }),
    asynchronous: false,
  });
}

/** Spacecraft bus in its body frame (metres): x along-track, y cross-track (array axis), z up (away from the Earth). */
function busPrimitive(s: number, r: () => number): Cesium.Primitive {
  const parts: Part[] = [];
  const h = s * (1.25 + 0.3 * r());
  const metal = ["#b9c0ca", "#a7aeb9", "#c8cdd5"][Math.floor(r() * 3)];
  const foil = r() < 0.45 ? "#c9a14a" : "#d9dde3"; // gold or silver multi-layer insulation
  parts.push([boxG(s, s, h), [0, 0, 0], metal]);
  parts.push([boxG(s * 1.03, s * 1.03, h * 0.42), [0, 0, -h * 0.18], foil]);
  parts.push([boxG(s * 1.06, s * 1.06, s * 0.05), [0, 0, h * 0.05], "#6d7480"]);
  parts.push([boxG(s * 1.06, s * 1.06, s * 0.05), [0, 0, h * 0.5], "#6d7480"]);
  // instrument boxes, radiators and thrusters
  parts.push([boxG(s * 0.35, s * 0.3, s * 0.4), [s * 0.62, s * 0.2, h * 0.2], "#8b929d"]);
  parts.push([boxG(s * 0.3, s * 0.32, s * 0.3), [-s * 0.6, -s * 0.18, -h * 0.1], "#9aa1ab"]);
  parts.push([boxG(s * 0.04, s * 0.9, h * 0.7), [s * 0.53, 0, h * 0.05], "#e8ebef"]);
  parts.push([cylG(s * 0.5, s * 0.16, s * 0.16), [-s * 0.25, s * 0.25, h / 2 + s * 0.25], "#d7dbe1"]);
  for (const [x, y] of [[0.42, 0.42], [-0.42, 0.42], [0.42, -0.42], [-0.42, -0.42]])
    parts.push([cylG(s * 0.12, s * 0.02, s * 0.05, 16), [x * s, y * s, -h / 2 - s * 0.06], "#5b616b"]);
  // main reflector on a boom, facing the Earth, with its feed and struts
  const dishR = s * (0.55 + 0.2 * r());
  parts.push([cylG(s * 0.5, s * 0.04, s * 0.04, 16), [s * 0.2, 0, -h / 2 - s * 0.25], "#9aa1ab"]);
  parts.push([cylG(dishR * 0.32, dishR, dishR * 0.18), [s * 0.2, 0, -h / 2 - s * 0.5 - dishR * 0.16], "#f2f4f7"]);
  parts.push([cylG(dishR * 0.9, s * 0.03, s * 0.03, 12), [s * 0.2, 0, -h / 2 - s * 0.5 - dishR * 0.75], "#80868f"]);
  parts.push([cylG(s * 0.1, s * 0.07, s * 0.07, 16), [s * 0.2, 0, -h / 2 - s * 0.5 - dishR * 1.2], "#c9ced6"]);
  // a second, smaller dish and a whip antenna on top
  parts.push([cylG(s * 0.12, s * 0.28, s * 0.06), [-s * 0.3, -s * 0.25, h / 2 + s * 0.1], "#eef1f5"]);
  parts.push([cylG(s * 0.9, s * 0.012, s * 0.012, 8), [s * 0.3, -s * 0.3, h / 2 + s * 0.45], "#c0c5cc"]);
  // array drive shafts
  for (const side of [-1, 1]) parts.push([cylG(s * 0.45, s * 0.05, s * 0.05, 16), [0, side * (s / 2 + s * 0.22), 0], "#9aa1ab", ROT_X90]);
  void ROT_Y90;
  return primitiveOf(parts);
}

/** Two solar wings in their own frame: y along the wings, z the cell normal (turned to the Sun each frame). */
function arrayPrimitive(s: number, r: () => number): Cesium.Primitive {
  const parts: Part[] = [];
  const pw = s * 1.05, pl = s * (2.6 + 0.8 * r()), cols = 4, rows = 10;
  for (const side of [-1, 1]) {
    const y0 = side * (s / 2 + s * 0.45 + pl / 2);
    parts.push([boxG(pw, pl, s * 0.03), [0, y0, -s * 0.02], "#d5dae1"]); // frame and grid lines
    parts.push([boxG(s * 0.06, pl * 1.01, s * 0.06), [0, y0, -s * 0.04], "#aab1bb"]); // spar
    for (let i = 0; i < cols; i++)
      for (let j = 0; j < rows; j++) {
        const cx = -pw / 2 + (pw / cols) * (i + 0.5);
        const cy = y0 - pl / 2 + (pl / rows) * (j + 0.5);
        const shade = ["#123a9c", "#1543ad", "#10358f", "#1848b5"][(i * 7 + j * 3) % 4];
        parts.push([boxG((pw / cols) * 0.9, (pl / rows) * 0.9, s * 0.035), [cx, cy, 0], shade]);
      }
  }
  return primitiveOf(parts);
}


/** Equirectangular cloud texture: domain-warped value noise, cloudier in the tropics and the storm belts. */
function cloudTexture(w = 3072, h = 1536): string {
  const r = rng(7);
  const lattices = Array.from({ length: 7 }, (_, o) => {
    const nx = 6 * 2 ** o, ny = 3 * 2 ** o + 1;
    return { nx, ny, v: Float32Array.from({ length: nx * ny }, () => r()) };
  });
  const noise = (u: number, v: number, o0: number, o1: number) => {
    let sum = 0, amp = 0.5, norm = 0;
    for (let o = o0; o < o1; o++) {
      const L = lattices[o];
      const x = u * L.nx, y = v * (L.ny - 1);
      const xi = Math.floor(x), yi = Math.min(Math.floor(y), L.ny - 2);
      const fx = x - xi, fy = y - yi;
      const sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy);
      const x0 = ((xi % L.nx) + L.nx) % L.nx, x1 = (x0 + 1) % L.nx;
      const a = L.v[yi * L.nx + x0], b = L.v[yi * L.nx + x1], c = L.v[(yi + 1) * L.nx + x0], d = L.v[(yi + 1) * L.nx + x1];
      sum += amp * (a + (b - a) * sx + (c - a + (a - b - c + d) * sx) * sy);
      norm += amp;
      amp *= 0.5;
    }
    return sum / norm;
  };
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d")!;
  const img = ctx.createImageData(w, h);
  for (let j = 0; j < h; j++) {
    const v = j / (h - 1);
    const lat = 90 - 180 * v;
    const al = Math.abs(lat);
    const belt = 0.11 * Math.exp(-(((lat - 6) / 9) ** 2)) + 0.13 * Math.exp(-(((al - 55) / 13) ** 2)) - 0.1 * Math.exp(-(((al - 24) / 9) ** 2));
    for (let i = 0; i < w; i++) {
      const u = i / w;
      const wu = noise(u, v, 0, 2), wv = noise((u + 0.37) % 1, v, 0, 2);
      const n = noise((u + 0.1 * wu + 1) % 1, Math.min(Math.max(v + 0.05 * (wv - 0.5), 0), 1), 2, 7) + belt;
      const a = Math.min(Math.max((n - 0.57) / 0.13, 0), 1) ** 1.2;
      const k = (j * w + i) * 4;
      const g = 236 + 19 * a;
      img.data[k] = g;
      img.data[k + 1] = g;
      img.data[k + 2] = g + 2;
      img.data[k + 3] = 245 * a;
    }
  }
  ctx.putImageData(img, 0, 0);
  return canvas.toDataURL("image/png");
}


/** A circular orbit in the inertial frame: radius (km), inclination and node (rad), phase at t = 0 (rad). */
class Ring {
  w: number;
  p: V;
  q: V;
  constructor(public r: number, inc: number, node: number, public u0: number) {
    this.w = SAT_SPEED * (7900 / r) ** 1.5;
    const cn = Math.cos(node), sn = Math.sin(node), ci = Math.cos(inc), si = Math.sin(inc);
    this.p = new C3(cn, sn, 0); // towards the ascending node
    this.q = new C3(-sn * ci, cn * ci, si); // 90 degrees further along
  }
  dir(u: number): V {
    return add(mul(this.p, Math.cos(u)), mul(this.q, Math.sin(u)));
  }
  state(t: number): { p: V; v: V; up: V; u: number } {
    const u = this.u0 + this.w * t;
    const up = this.dir(u);
    return { p: mul(up, this.r), up, v: add(mul(this.p, -Math.sin(u)), mul(this.q, Math.cos(u))), u };
  }
  line(n = 256): V[] {
    return Array.from({ length: n + 1 }, (_, i) => mul(this.dir((2 * Math.PI * i) / n), this.r * 1000));
  }
}

function ringCanvas(): HTMLCanvasElement {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const g = c.getContext("2d")!;
  const grad = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  grad.addColorStop(0, "rgba(255,196,84,0.55)");
  grad.addColorStop(0.18, "rgba(255,190,80,0.25)");
  grad.addColorStop(0.62, "rgba(255,176,60,0)");
  grad.addColorStop(0.7, "rgba(255,186,72,0.95)");
  grad.addColorStop(0.78, "rgba(255,176,60,0)");
  grad.addColorStop(1, "rgba(255,176,60,0)");
  g.fillStyle = grad;
  g.fillRect(0, 0, 128, 128);
  return c;
}

export default function CinematicIntro({ onDone }: { onDone?: () => void }) {
  const host = useRef<HTMLDivElement>(null);
  const [alert, setAlert] = useState(false);
  const [failed, setFailed] = useState<string | null>(null);
  const doneRef = useRef(onDone);
  doneRef.current = onDone;

  useEffect(() => {
    const el = host.current;
    if (!el) return;
    let widget: Cesium.CesiumWidget;
    try {
      widget = new Cesium.CesiumWidget(el, {
        baseLayer: Cesium.ImageryLayer.fromProviderAsync(
          Cesium.TileMapServiceImageryProvider.fromUrl(Cesium.buildModuleUrl("Assets/Textures/NaturalEarthII")),
          {},
        ),
        msaaSamples: 4,
      });
    } catch (e) {
      setFailed(e instanceof Error ? e.message : String(e));
      return;
    }
    let stopped = false;
    const scene = widget.scene;
    const camera = widget.camera;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const gibs = (layer: string, ext: string, max: number) =>
      new Cesium.UrlTemplateImageryProvider({
        url: `https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/${layer}/default/GoogleMapsCompatible_Level${max}/{z}/{y}/{x}.${ext}`,
        maximumLevel: max,
        credit: new Cesium.Credit("NASA GIBS"),
      });
    const day = widget.imageryLayers.addImageryProvider(gibs("BlueMarble_NextGeneration", "jpeg", 8));
    day.brightness = 1.1;
    day.contrast = 1.15;
    day.saturation = 1.3;
    day.nightAlpha = 0.0;
    const night = widget.imageryLayers.addImageryProvider(gibs("VIIRS_Black_Marble", "png", 8));
    night.dayAlpha = 0.0;
    night.nightAlpha = 1.0;
    night.brightness = 1.6;
    const cloudTimer = window.setTimeout(() => {
      if (stopped) return;
      void Cesium.SingleTileImageryProvider.fromUrl(cloudTexture()).then((p) => {
        if (stopped || widget.isDestroyed()) return;
        const layer = widget.imageryLayers.addImageryProvider(p);
        layer.alpha = 0.95;
        layer.brightness = 1.2;
        layer.nightAlpha = 0.12;
        widget.imageryLayers.raise(night); // city lights above the dimmed night-side clouds
      });
    }, 50);
    scene.globe.enableLighting = true;
    scene.globe.dynamicAtmosphereLighting = true;
    scene.globe.showGroundAtmosphere = true;
    scene.globe.atmosphereSaturationShift = 0.15;
    scene.fog.enabled = false;
    if (scene.skyAtmosphere) {
      scene.skyAtmosphere.brightnessShift = 0.2;
      scene.skyAtmosphere.saturationShift = 0.35;
    }
    scene.screenSpaceCameraController.enableInputs = false;
    widget.clock.shouldAnimate = false;
    const start = Cesium.JulianDate.now();
    widget.clock.currentTime = start;

    // inertial (TEME) <-> Earth-fixed at a given scene time
    const time = new Cesium.JulianDate();
    const toFixed = new Cesium.Matrix3();
    const fixedAt = (t: number) => {
      Cesium.JulianDate.addSeconds(start, t * EARTH_WARP, time);
      widget.clock.currentTime = time;
      return Cesium.Transforms.computeTemeToPseudoFixedMatrix(time, toFixed);
    };
    const F = (m: Cesium.Matrix3, v: V) => Cesium.Matrix3.multiplyByVector(m, v, new C3());

    // camera: sunlit side towards the upper left, night side with city lights to the right
    const m0 = fixedAt(0);
    const sunI = unit(Cesium.Simon1994PlanetaryPositions.computeSunPositionInEarthInertialFrame(start, new C3()));
    const zI = new C3(0, 0, 1);
    const east = unit(cross(zI, sunI));
    const camBase = unit(add(add(mul(sunI, Math.cos(1.05)), mul(east, Math.sin(1.05))), mul(zI, 0.42)));
    void m0;

    // satellites: varied altitudes and inclinations; the last two meet at a node (the predicted close approach)
    const r = rng(5);
    const rings: Ring[] = [];
    const actors: { ring: Ring; bus: Cesium.Primitive; wings: Cesium.Primitive }[] = [];
    const camNode = Math.atan2(camBase.y, camBase.x);
    for (let i = 0; i < 12; i++) {
      const ring = new Ring(6378 * (1.28 + 0.62 * r()), (15 + 85 * r()) * (Math.PI / 180), camNode + (2 * Math.PI * i) / 12 + 0.3 * r(), 2 * Math.PI * r());
      rings.push(ring);
    }
    const RA = 6378 * 1.42, node = camNode + 0.55;
    const pairA = new Ring(RA, (28 * Math.PI) / 180, node, -1.6);
    const pairB = new Ring(RA, (78 * Math.PI) / 180, node, -1.6 - 0.3); // a little behind: a close pass, no contact
    rings.push(pairA, pairB);
    rings.forEach((ring, i) => {
      const s = (i >= 12 ? 230 : 170 + 90 * r()) * 1000;
      const rr = rng(200 + i);
      actors.push({ ring, bus: scene.primitives.add(busPrimitive(s, rr)) as Cesium.Primitive, wings: scene.primitives.add(arrayPrimitive(s, rr)) as Cesium.Primitive });
    });
    const lines = scene.primitives.add(new Cesium.PolylineCollection()) as Cesium.PolylineCollection;
    rings.forEach((ring, i) =>
      lines.add({ positions: ring.line(), width: i >= 12 ? 1.6 : 1.0, material: Cesium.Material.fromType("Color", { color: Cesium.Color.fromCssColorString(i >= 12 ? "#8fc0ff" : "#cfe2ff").withAlpha(i >= 12 ? 0.55 : 0.2) }) }),
    );

    // closest-approach marker at the shared node
    const markers = scene.primitives.add(new Cesium.BillboardCollection()) as Cesium.BillboardCollection;
    const ring = ringCanvas();
    const nodeDirs = [pairA.dir(0), pairA.dir(Math.PI)];
    const marks = nodeDirs.map(() => markers.add({ image: ring, show: false, scale: 1, position: C3.ZERO }));
    const labels = scene.primitives.add(new Cesium.LabelCollection()) as Cesium.LabelCollection;
    const label = labels.add({
      text: "Predicted closest approach", show: false, position: C3.ZERO, font: "500 13px system-ui, sans-serif",
      fillColor: Cesium.Color.fromCssColorString("#ffcf7a"), outlineColor: Cesium.Color.BLACK, outlineWidth: 3,
      style: Cesium.LabelStyle.FILL_AND_OUTLINE, pixelOffset: new Cesium.Cartesian2(0, -44), horizontalOrigin: Cesium.HorizontalOrigin.CENTER,
    });

    const basis = new Cesium.Matrix3(), wbasis = new Cesium.Matrix3(), lineM = new Cesium.Matrix4();
    const t0 = performance.now();
    let alerted = false, alertOn = false, told = false;
    const frame = () => {
      const t = reduced ? 0 : (performance.now() - t0) / 1000;
      const m = fixedAt(t);
      // camera: a slow orbit around the Earth with a gentle breathing zoom
      const yaw = 0.35 * Math.sin((2 * Math.PI * t) / 140) + 0.004 * t;
      const cy = Math.cos(yaw), sy = Math.sin(yaw);
      const camI = new C3(camBase.x * cy - camBase.y * sy, camBase.x * sy + camBase.y * cy, camBase.z);
      const dist = CAM_DIST_KM * (1 - 0.07 * (0.5 - 0.5 * Math.cos((2 * Math.PI * t) / 70)));
      const posI = mul(unit(camI), dist * 1000);
      const dirI = mul(unit(camI), -1);
      const upI = unit(C3.subtract(zI, mul(dirI, C3.dot(zI, dirI)), new C3()));
      camera.setView({ destination: F(m, posI), orientation: { direction: F(m, dirI), up: F(m, upI) } });
      const camF = F(m, posI);
      // the sun in the inertial frame, for the solar wings
      for (const a of actors) {
        const { p, v, up } = a.ring.state(t);
        const y = cross(up, v);
        const pF = F(m, mul(p, 1000));
        Cesium.Matrix3.setColumn(basis, 0, F(m, v), basis);
        Cesium.Matrix3.setColumn(basis, 1, F(m, y), basis);
        Cesium.Matrix3.setColumn(basis, 2, F(m, up), basis);
        a.bus.modelMatrix = Cesium.Matrix4.fromRotationTranslation(basis, pF, a.bus.modelMatrix);
        const face = unit(add(F(m, sunI), mul(unit(C3.subtract(camF, pF, new C3())), 1.2)));
        const yF = F(m, y);
        const zn = unit(C3.subtract(face, mul(yF, C3.dot(face, yF)), new C3()));
        Cesium.Matrix3.setColumn(wbasis, 0, cross(yF, zn), wbasis);
        Cesium.Matrix3.setColumn(wbasis, 1, yF, wbasis);
        Cesium.Matrix3.setColumn(wbasis, 2, zn, wbasis);
        a.wings.modelMatrix = Cesium.Matrix4.fromRotationTranslation(wbasis, pF, a.wings.modelMatrix);
      }
      lines.modelMatrix = Cesium.Matrix4.fromRotation(m, lineM);
      // amber marker while the pair is within ~25 degrees of a shared node
      const uA = pairA.state(t).u;
      let near = -1;
      nodeDirs.forEach((_, k) => {
        const d = Math.atan2(Math.sin(uA - k * Math.PI - 0.15), Math.cos(uA - k * Math.PI - 0.15));
        if (Math.abs(d) < 0.42) near = k;
        const mk = marks[k];
        mk.show = Math.abs(d) < 0.42;
        if (mk.show) {
          const f = 1 - Math.abs(d) / 0.42;
          mk.position = F(m, mul(nodeDirs[k], RA * 1000));
          mk.scale = 0.55 + 0.25 * Math.sin(t * 5);
          mk.color = Cesium.Color.WHITE.withAlpha(Math.min(1, f * 1.6));
        }
      });
      label.show = near >= 0;
      if (near >= 0) label.position = F(m, mul(nodeDirs[near], RA * 1000));
      if (near >= 0 && !alertOn) { alertOn = true; alerted = true; setAlert(true); }
      if (near < 0 && alertOn) {
        alertOn = false;
        setAlert(false);
        if (alerted && !told) { told = true; doneRef.current?.(); }
      }
    };
    scene.preRender.addEventListener(frame);
    if (reduced) window.setTimeout(() => doneRef.current?.(), 0);
    return () => {
      stopped = true;
      window.clearTimeout(cloudTimer);
      if (!widget.isDestroyed()) widget.destroy();
    };
  }, []);

  if (failed) return <div className="panel p-6 text-sm text-ink-2">The 3-D scene could not start ({failed}).</div>;
  return (
    <div className="cinema relative overflow-hidden rounded-2xl">
      <div ref={host} className="h-[560px] w-full sm:h-[680px]" aria-label="Animated 3-D view of satellites orbiting the Earth, with a predicted close approach" role="img" />
      <div className="cinema-flare pointer-events-none absolute inset-0" />
      <div className="cinema-vignette pointer-events-none absolute inset-0" />
      <div className="pointer-events-none absolute left-6 top-6 max-w-md">
        <p className="brand-name text-3xl tracking-[0.18em] text-white sm:text-4xl">ASTRAVEX</p>
        <p className="mt-2 text-sm text-[#c5d3ef] sm:text-base">AI-powered satellite collision risk prediction</p>
        <p className={`mt-4 inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs transition-opacity duration-500 ${alert ? "opacity-100" : "opacity-0"}`} style={{ borderColor: "rgba(255,190,90,0.5)", color: "#ffcf7a", background: "rgba(40,24,4,0.55)" }}>
          <span className="inline-block size-2 rounded-full bg-[#ffb648]" /> Close approach predicted between two satellites
        </p>
      </div>
      <p className="pointer-events-none absolute bottom-3 left-6 right-6 text-[11px] text-[#8f9cb8]">
        Illustrative scene: satellites and their orbits are drawn far larger than life. Earth imagery: NASA Blue Marble and Black Marble (GIBS); 3-D engine: CesiumJS.
      </p>
    </div>
  );
}
