// Decorative "orrery" drawn around the backdrop Earth (dark theme only): procedurally painted planets on glowing
// orbits, plus a mission-control overlay on the globe (pulsing ground-station markers, light arcs, scanner rings).
// Pure canvas 2-D; the Earth's WebGL canvas sits between the back layer (orbits, planets) and the front layer (HUD),
// so a planet passing behind the globe is hidden by it. All geometry matches EarthBackdrop's shader.

export type PlanetKind = "moon" | "mars" | "giant" | "ice";

// --------------------------------------------------------------------------------------------- procedural paint

function hash3(x: number, y: number, z: number): number {
  let n = Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791);
  n = Math.imul(n ^ (n >>> 13), 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}

function noise3(x: number, y: number, z: number): number {
  const ix = Math.floor(x), iy = Math.floor(y), iz = Math.floor(z);
  const fx = x - ix, fy = y - iy, fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx), uy = fy * fy * (3 - 2 * fy), uz = fz * fz * (3 - 2 * fz);
  const l = (a: number, b: number, t: number) => a + (b - a) * t;
  return l(
    l(l(hash3(ix, iy, iz), hash3(ix + 1, iy, iz), ux), l(hash3(ix, iy + 1, iz), hash3(ix + 1, iy + 1, iz), ux), uy),
    l(l(hash3(ix, iy, iz + 1), hash3(ix + 1, iy, iz + 1), ux), l(hash3(ix, iy + 1, iz + 1), hash3(ix + 1, iy + 1, iz + 1), ux), uy),
    uz,
  );
}

function fbm(x: number, y: number, z: number, oct = 4): number {
  let v = 0, a = 0.5;
  for (let k = 0; k < oct; k++) {
    v += a * noise3(x, y, z);
    x = x * 2.03 + 17.1; y = y * 2.03 + 5.3; z = z * 2.03 + 11.7;
    a *= 0.5;
  }
  return v;
}

const clamp01 = (v: number) => (v < 0 ? 0 : v > 1 ? 1 : v);
const smooth = (e0: number, e1: number, v: number) => {
  const t = clamp01((v - e0) / (e1 - e0));
  return t * t * (3 - 2 * t);
};
const mix3 = (a: number[], b: number[], t: number) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

// the Sun is to the right of the screen, as in the Earth shader (y up, z towards the viewer)
const LIGHT = (() => {
  const v = [0.9, 0.32, 0.42];
  const m = Math.hypot(v[0], v[1], v[2]);
  return v.map((c) => c / m);
})();

const RING_INNER = 1.32, RING_OUTER = 2.3, RING_FLAT = 0.27, RING_TILT = (-17 * Math.PI) / 180;

/** Surface colour of a planet at a point of the unit sphere (planet frame, y = rotation axis). */
function surface(kind: PlanetKind, x: number, y: number, z: number): number[] {
  const lat = Math.asin(Math.max(-1, Math.min(1, y)));
  if (kind === "moon") {
    const maria = smooth(0.48, 0.62, fbm(x * 2.2 + 3, y * 2.2, z * 2.2));
    let c = 0.66 - 0.26 * maria + 0.12 * (fbm(x * 9, y * 9, z * 9) - 0.5);
    // craters: darker floors with bright rims, at two scales
    for (const sc of [7, 15]) {
      const px = x * sc, py = y * sc, pz = z * sc;
      const cx = Math.floor(px), cy = Math.floor(py), cz = Math.floor(pz);
      const ox = hash3(cx, cy, cz), oy = hash3(cx + 7, cy, cz), oz = hash3(cx, cy + 3, cz + 9);
      const d = Math.hypot(px - cx - ox, py - cy - oy, pz - cz - oz);
      const r = 0.18 + 0.22 * hash3(cx + 1, cy + 2, cz + 3);
      if (hash3(cx + 5, cy + 1, cz) > 0.45) c += d < r ? -0.12 * (1 - d / r) : 0.1 * Math.exp(-((d - r) * (d - r)) * 400);
    }
    return [c * 0.98, c * 0.97, c * 1.02];
  }
  if (kind === "mars") {
    const f = fbm(x * 2.6 + 1, y * 2.6, z * 2.6, 5);
    let c = mix3([0.78, 0.38, 0.2], [0.42, 0.18, 0.11], smooth(0.42, 0.7, f));
    c = mix3(c, [0.9, 0.62, 0.42], smooth(0.62, 0.8, fbm(x * 5 + 9, y * 5, z * 5)) * 0.35);
    return mix3(c, [0.97, 0.95, 0.94], smooth(1.18, 1.3, Math.abs(lat) + 0.08 * f));
  }
  if (kind === "giant") {
    const warp = 1.6 * fbm(x * 2.2, y * 3.5, z * 2.2, 4);
    const b = Math.sin(lat * 15 + warp * 2.4);
    const b2 = Math.sin(lat * 37 + warp * 5);
    let c = mix3([0.95, 0.87, 0.72], [0.82, 0.58, 0.36], smooth(-0.4, 0.8, b));
    c = mix3(c, [0.62, 0.36, 0.2], smooth(0.55, 1, b2) * 0.45);
    // a great storm
    const s = Math.hypot((Math.atan2(x, z) - 0.55) * 2.2, (lat + 0.36) * 4.5);
    return mix3(c, [0.78, 0.36, 0.22], smooth(0.9, 0.35, s) * 0.8);
  }
  // ice giant
  const warp = fbm(x * 2, y * 3, z * 2, 3);
  const b = Math.sin(lat * 9 + warp * 3);
  let c = mix3([0.5, 0.78, 0.95], [0.28, 0.5, 0.88], smooth(-0.6, 0.9, b));
  const s = Math.hypot((Math.atan2(x, z) + 0.4) * 2.5, (lat - 0.4) * 5);
  c = mix3(c, [0.12, 0.22, 0.52], smooth(0.8, 0.3, s) * 0.7);
  return c;
}

const HALO: Record<PlanetKind, number[] | null> = {
  moon: null,
  mars: [1.0, 0.55, 0.35],
  giant: [1.0, 0.82, 0.6],
  ice: [0.5, 0.85, 1.0],
};

const AXIAL_TILT: Record<PlanetKind, number> = { moon: 0.1, mars: 0.35, giant: RING_TILT, ice: -0.5 };

/** Paints one planet (with rings for the giant) into an offscreen canvas; `r` is the disc radius in pixels. */
export function paintPlanet(kind: PlanetKind, r: number): HTMLCanvasElement {
  const extent = kind === "giant" ? RING_OUTER + 0.05 : 1.2;
  const size = Math.ceil(2 * extent * r);
  const cv = document.createElement("canvas");
  cv.width = cv.height = size;
  const ctx = cv.getContext("2d");
  if (!ctx) return cv;
  const img = ctx.createImageData(size, size);
  const px = img.data;
  const c0 = size / 2;
  const tilt = AXIAL_TILT[kind], ct = Math.cos(tilt), st = Math.sin(tilt);
  const halo = HALO[kind];
  const lx2 = LIGHT[0], ly2 = -LIGHT[1], ll = Math.hypot(lx2, ly2); // 2-D light direction, canvas coordinates

  for (let j = 0; j < size; j++) {
    for (let i = 0; i < size; i++) {
      const x = (i + 0.5 - c0) / r, yc = (j + 0.5 - c0) / r; // canvas coords (y down), units of the radius
      const d2 = x * x + yc * yc, d = Math.sqrt(d2);
      let R = 0, G = 0, B = 0, A = 0;

      // ring (giant): plane coordinates after undoing the ring tilt
      let ringA = 0, ringC: number[] = [0, 0, 0], ringFront = false;
      if (kind === "giant") {
        const u = x * Math.cos(-RING_TILT) - yc * Math.sin(-RING_TILT);
        const v = x * Math.sin(-RING_TILT) + yc * Math.cos(-RING_TILT);
        const rho = Math.hypot(u, v / RING_FLAT);
        if (rho > RING_INNER && rho < RING_OUTER) {
          const t = (rho - RING_INNER) / (RING_OUTER - RING_INNER);
          let dens = 0.55 + 0.25 * Math.sin(rho * 38) + 0.2 * Math.sin(rho * 91 + 1.3);
          dens *= smooth(0, 0.06, t) * smooth(1, 0.9, t);
          if (t > 0.62 && t < 0.67) dens *= 0.12; // the dark gap
          if (t < 0.18) dens *= 0.45; // faint inner ring
          ringFront = v > 0;
          // planet shadow on the far side of the ring
          const s = (x * lx2 + yc * ly2) / ll;
          const perp = Math.hypot(x - (s * lx2) / ll, yc - (s * ly2) / ll);
          const shadow = s < 0 && perp < 0.98 ? 0.18 : 1;
          const tone = 0.78 + 0.18 * Math.sin(rho * 13);
          ringC = [0.92 * tone * shadow, 0.84 * tone * shadow, 0.7 * tone * shadow];
          ringA = clamp01(dens) * 0.92;
        }
      }

      if (d < 1) {
        const nz = Math.sqrt(1 - d2);
        const nx = x, ny = -yc; // y up
        // rotate into the planet frame (axial tilt about the view axis)
        const ux = nx * ct + ny * st, uy = -nx * st + ny * ct;
        const col = surface(kind, ux, uy, nz);
        const ndl = nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2];
        const lit = 0.025 + 1.05 * smooth(-0.08, 0.75, ndl);
        // faint blue earthshine on the night side, rim light from the atmosphere
        const rim = Math.pow(1 - nz, 3);
        R = col[0] * lit + 0.02 * (1 - lit);
        G = col[1] * lit + 0.035 * (1 - lit);
        B = col[2] * lit + 0.07 * (1 - lit);
        if (halo) {
          const day = smooth(-0.2, 0.4, ndl);
          R += halo[0] * rim * 0.5 * day; G += halo[1] * rim * 0.5 * day; B += halo[2] * rim * 0.5 * day;
        }
        A = clamp01((1 - d) * r * 1.2); // anti-aliased limb
        if (A < 1 && ringA > 0 && !ringFront) {
          // behind the limb edge: blend the back ring into the anti-aliased edge
          R = R * A + ringC[0] * (1 - A); G = G * A + ringC[1] * (1 - A); B = B * A + ringC[2] * (1 - A);
          A = A + ringA * (1 - A);
        }
        if (ringA > 0 && ringFront) {
          R = R * (1 - ringA) + ringC[0] * ringA; G = G * (1 - ringA) + ringC[1] * ringA; B = B * (1 - ringA) + ringC[2] * ringA;
        }
      } else {
        if (halo) {
          const ang = (x * LIGHT[0] - yc * LIGHT[1]) / (d || 1);
          const g = Math.exp(-(d - 1) * 26) * 0.55 * smooth(-0.4, 0.6, ang);
          R = halo[0]; G = halo[1]; B = halo[2]; A = g;
        }
        if (ringA > 0) {
          R = R * A * (1 - ringA) + ringC[0] * ringA;
          G = G * A * (1 - ringA) + ringC[1] * ringA;
          B = B * A * (1 - ringA) + ringC[2] * ringA;
          A = ringA + A * (1 - ringA);
          if (A > 0) { R /= A; G /= A; B /= A; }
        }
      }
      const k = (j * size + i) * 4;
      px[k] = Math.round(clamp01(R) * 255);
      px[k + 1] = Math.round(clamp01(G) * 255);
      px[k + 2] = Math.round(clamp01(B) * 255);
      px[k + 3] = Math.round(clamp01(A) * 255);
    }
  }
  ctx.putImageData(img, 0, 0);
  return cv;
}

// --------------------------------------------------------------------------------------------- scene geometry

/** Earth disc in CSS pixels, identical to EarthBackdrop's shader. */
export function earthGeometry(w: number, h: number) {
  const R = Math.max(w * 0.8, h * 0.95);
  return { R, cx: w * 0.6, cy: h * 0.6 + R };
}

interface Orbit {
  kind: PlanetKind;
  a: number;       // semi-major axis, Earth radii
  k: number;       // apparent flattening of the orbit ellipse (sin of the viewing elevation)
  psi: number;     // tilt of the ellipse on screen, degrees
  period: number;  // seconds per revolution; negative = the other way round
  phase: number;   // starting angle, degrees (90 = top of the far side)
  size: number;    // disc radius as a share of the shorter screen side
  trail: string;   // r,g,b of the orbit trail
}

// laid out so that on common screens the Moon arcs high, the red planet rises over the limb, the giants cross the sky
const ORBITS: Orbit[] = [
  { kind: "moon", a: 1.3, k: 0.8, psi: -12, period: 170, phase: 98, size: 0.024, trail: "200,210,230" },
  { kind: "mars", a: 1.5, k: 0.6, psi: 20, period: -260, phase: 76, size: 0.018, trail: "255,150,100" },
  { kind: "giant", a: 1.75, k: 0.62, psi: -24, period: 520, phase: 104, size: 0.042, trail: "255,210,150" },
  { kind: "ice", a: 2.15, k: 0.55, psi: 9, period: -640, phase: 84, size: 0.028, trail: "130,200,255" },
];

function orbitPoint(o: Orbit, theta: number, R: number, cx: number, cy: number) {
  const a = o.a * R, b = a * o.k, ps = (o.psi * Math.PI) / 180;
  const ex = a * Math.cos(theta), ey = b * Math.sin(theta);
  const X = ex * Math.cos(ps) - ey * Math.sin(ps), Y = ex * Math.sin(ps) + ey * Math.cos(ps);
  return { x: cx + X, y: cy - Y, far: Math.sin(theta) };
}

// --------------------------------------------------------------------------------------------- ground network

// [lat, lon] of real spaceports and deep-space / tracking stations (decorative markers, no labels)
const SITES: [number, number][] = [
  [49.87, 8.62], [67.86, 20.96], [45.92, 63.34], [13.72, 80.23], [12.97, 77.59], [19.61, 110.95], [30.4, 130.97],
  [40.96, 100.29], [-35.4, 148.98], [5.24, -52.77], [28.49, -80.58], [34.74, -120.57], [62.93, 40.58],
  [-39.26, 177.86], [78.23, 15.4], [-25.89, 27.69], [40.43, -4.25], [35.43, -116.89], [1.35, 103.82], [25.2, 55.27],
];
const LINKS: [number, number][] = [
  [0, 4], [0, 2], [4, 5], [5, 6], [2, 7], [1, 0], [14, 12], [3, 8], [16, 9], [10, 16], [17, 10], [15, 0], [7, 6],
  [19, 4], [18, 5], [12, 2], [19, 0], [18, 8],
];

const TILT = (-36 * Math.PI) / 180;
const DEG = Math.PI / 180;

/** Unit vector of a geographic point in the view frame of the Earth shader (z towards the viewer). */
function viewVector(lat: number, lon: number, lon0: number): [number, number, number] {
  const ex = Math.cos(lat) * Math.sin(lon - lon0), ey = Math.sin(lat), ez = Math.cos(lat) * Math.cos(lon - lon0);
  return [ex, ey * Math.cos(TILT) - ez * Math.sin(TILT), ey * Math.sin(TILT) + ez * Math.cos(TILT)];
}

// --------------------------------------------------------------------------------------------- the renderer

export class Orrery {
  private sprites = new Map<PlanetKind, HTMLCanvasElement>();

  constructor(private back: HTMLCanvasElement, private front: HTMLCanvasElement) {}

  /** Paint the planets one at a time so the first frames stay smooth. */
  prepare(onReady: () => void) {
    const kinds: PlanetKind[] = ["giant", "moon", "ice", "mars"];
    const minSide = Math.min(window.innerWidth, window.innerHeight);
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    let i = 0;
    const next = () => {
      if (i >= kinds.length) return;
      const kind = kinds[i++];
      const o = ORBITS.find((q) => q.kind === kind)!;
      const r = Math.max(12, Math.round(o.size * minSide * 1.25 * dpr)); // a little headroom for the near side
      this.sprites.set(kind, paintPlanet(kind, r));
      onReady();
      window.setTimeout(next, 30);
    };
    window.setTimeout(next, 60);
  }

  private fit(cv: HTMLCanvasElement): CanvasRenderingContext2D | null {
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    const w = Math.round(cv.clientWidth * dpr), h = Math.round(cv.clientHeight * dpr);
    if (cv.width !== w || cv.height !== h) {
      cv.width = w;
      cv.height = h;
    }
    const ctx = cv.getContext("2d");
    if (!ctx) return null;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cv.clientWidth, cv.clientHeight);
    return ctx;
  }

  /** `t` seconds since start, `lon0` the shader's centre longitude (radians), `fade` 0..1. */
  draw(t: number, lon0: number, fade: number) {
    const w = this.back.clientWidth, h = this.back.clientHeight;
    if (!w || !h) return;
    const { R, cx, cy } = earthGeometry(w, h);
    const minSide = Math.min(w, h);
    this.drawOrbits(t, R, cx, cy, minSide, fade);
    this.drawHud(t, lon0, R, cx, cy, fade);
  }

  private drawOrbits(t: number, R: number, cx: number, cy: number, minSide: number, fade: number) {
    const ctx = this.fit(this.back);
    if (!ctx) return;
    ctx.globalAlpha = fade;
    for (const o of ORBITS) {
      const theta = o.phase * DEG + (t / o.period) * 2 * Math.PI;
      const dir = Math.sign(o.period);

      // the whole orbit, faint; its far half behind the globe is hidden by the Earth canvas on top
      ctx.lineWidth = 1;
      ctx.strokeStyle = `rgba(${o.trail},0.06)`;
      ctx.setLineDash([]);
      ctx.beginPath();
      for (let s = 0; s <= 180; s++) {
        const p = orbitPoint(o, (s / 180) * 2 * Math.PI, R, cx, cy);
        if (s) ctx.lineTo(p.x, p.y);
        else ctx.moveTo(p.x, p.y);
      }
      ctx.stroke();

      // a glowing trail behind the planet
      const steps = 28, span = 34 * DEG;
      ctx.lineCap = "round";
      for (let s = 0; s < steps; s++) {
        const th0 = theta - dir * span * (s / steps), th1 = theta - dir * span * ((s + 1) / steps);
        const p0 = orbitPoint(o, th0, R, cx, cy), p1 = orbitPoint(o, th1, R, cx, cy);
        const q = 1 - s / steps;
        ctx.strokeStyle = `rgba(${o.trail},${(0.55 * q * q).toFixed(3)})`;
        ctx.lineWidth = 0.6 + 1.6 * q;
        ctx.beginPath();
        ctx.moveTo(p0.x, p0.y);
        ctx.lineTo(p1.x, p1.y);
        ctx.stroke();
      }

      // the planet: smaller on the far side of its orbit
      const sprite = this.sprites.get(o.kind);
      if (!sprite) continue;
      const p = orbitPoint(o, theta, R, cx, cy);
      const r = o.size * minSide * (1 - 0.2 * p.far);
      const extent = o.kind === "giant" ? RING_OUTER + 0.05 : 1.2;
      const half = r * extent;
      if (p.x < -half * 2 || p.x > this.back.clientWidth + half * 2 || p.y < -half * 2 || p.y > this.back.clientHeight + half * 2) continue;
      // soft light around the planet
      const g = ctx.createRadialGradient(p.x, p.y, r * 0.8, p.x, p.y, r * 3.2);
      g.addColorStop(0, `rgba(${o.trail},0.16)`);
      g.addColorStop(1, `rgba(${o.trail},0)`);
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(p.x, p.y, r * 3.2, 0, 2 * Math.PI);
      ctx.fill();
      ctx.drawImage(sprite, p.x - half, p.y - half, half * 2, half * 2);
    }
    ctx.globalAlpha = 1;
  }

  private drawHud(t: number, lon0: number, R: number, cx: number, cy: number, fade: number) {
    const ctx = this.fit(this.front);
    if (!ctx) return;
    ctx.globalAlpha = fade;

    // scanner rings hugging the limb: dashed, slowly counter-rotating, with tick marks
    ctx.lineWidth = 1;
    ctx.strokeStyle = "rgba(120,180,255,0.32)";
    ctx.setLineDash([2, 9]);
    ctx.lineDashOffset = -t * 6;
    ctx.beginPath();
    ctx.arc(cx, cy, R * 1.035, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.strokeStyle = "rgba(120,180,255,0.18)";
    ctx.setLineDash([R * 0.05, R * 0.018]);
    ctx.lineDashOffset = t * 10;
    ctx.beginPath();
    ctx.arc(cx, cy, R * 1.075, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.setLineDash([]);
    // a sweeping bright arc on the inner ring
    const sweep = -Math.PI / 2 + Math.sin(t * 0.12) * 0.55;
    const sg = ctx.createLinearGradient(cx + Math.cos(sweep - 0.12) * R, cy + Math.sin(sweep - 0.12) * R, cx + Math.cos(sweep) * R, cy + Math.sin(sweep) * R);
    sg.addColorStop(0, "rgba(140,200,255,0)");
    sg.addColorStop(1, "rgba(160,215,255,0.7)");
    ctx.strokeStyle = sg;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(cx, cy, R * 1.035, sweep - 0.12, sweep);
    ctx.stroke();

    // ground network on the globe
    const proj = (v: number[]) => ({ x: cx + v[0] * R, y: cy - v[1] * R });
    const vecs = SITES.map(([la, lo]) => viewVector(la * DEG, lo * DEG, lon0));

    ctx.lineWidth = 1;
    LINKS.forEach(([i, j], n) => {
      const A = vecs[i], B = vecs[j];
      if (A[2] < 0.05 && B[2] < 0.05) return;
      const dot = Math.max(-1, Math.min(1, A[0] * B[0] + A[1] * B[1] + A[2] * B[2]));
      const om = Math.acos(dot);
      if (om < 1e-3 || om > 1.25) return; // skip very long links: their arcs would leave the globe
      const N = 36;
      const pts: { x: number; y: number; vis: boolean }[] = [];
      for (let s = 0; s <= N; s++) {
        const f = s / N;
        const wa = Math.sin((1 - f) * om) / Math.sin(om), wb = Math.sin(f * om) / Math.sin(om);
        const lift = 1 + 0.035 * om * Math.sin(Math.PI * f);
        const v = [(A[0] * wa + B[0] * wb) * lift, (A[1] * wa + B[1] * wb) * lift, (A[2] * wa + B[2] * wb) * lift];
        const vis = v[2] > 0 || v[0] * v[0] + v[1] * v[1] > 1;
        pts.push({ ...proj(v), vis });
      }
      ctx.strokeStyle = "rgba(255,170,90,0.32)";
      ctx.beginPath();
      let pen = false;
      for (const p of pts) {
        if (!p.vis) { pen = false; continue; }
        if (pen) ctx.lineTo(p.x, p.y);
        else ctx.moveTo(p.x, p.y);
        pen = true;
      }
      ctx.stroke();
      // a light pulse travelling along the link
      const f = ((t / 3.2 + n * 0.37) % 1 + 1) % 1;
      const p = pts[Math.round(f * N)];
      if (p.vis) {
        const g = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, 7);
        g.addColorStop(0, "rgba(255,235,200,0.95)");
        g.addColorStop(1, "rgba(255,160,80,0)");
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(p.x, p.y, 7, 0, 2 * Math.PI);
        ctx.fill();
      }
    });

    vecs.forEach((v, n) => {
      if (v[2] < 0.04) return;
      const p = proj(v);
      const vis = smooth(0.04, 0.25, v[2]);
      // pulsing ring
      const ph = ((t / 2.6 + n * 0.29) % 1 + 1) % 1;
      ctx.strokeStyle = `rgba(255,170,90,${(0.7 * (1 - ph) * vis).toFixed(3)})`;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.ellipse(p.x, p.y, 3 + ph * 16, (3 + ph * 16) * Math.max(0.3, v[2]), 0, 0, 2 * Math.PI);
      ctx.stroke();
      // glowing core
      const g = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, 9);
      g.addColorStop(0, `rgba(255,240,210,${(0.95 * vis).toFixed(3)})`);
      g.addColorStop(0.3, `rgba(255,170,80,${(0.6 * vis).toFixed(3)})`);
      g.addColorStop(1, "rgba(255,140,60,0)");
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 9, 0, 2 * Math.PI);
      ctx.fill();
    });
    ctx.globalAlpha = 1;
  }
}
