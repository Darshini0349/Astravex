// Procedural spacecraft models shared by the landing intro and the Satellite Inspector's 3-D focus view:
// satellites (foil bus, truss, solar wings, dish, thrusters), Starlink-style flat satellites, rocket upper stages
// and debris fragments. No external model files: everything is built from three.js primitives and canvas textures.
import * as THREE from "three";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";

function canvasTexture(size: number, draw: (g: CanvasRenderingContext2D, s: number) => void): THREE.Texture {
  const c = document.createElement("canvas");
  c.width = c.height = size;
  draw(c.getContext("2d")!, size);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

/** Crinkled MLI foil: a tileable normal map from value noise. */
let foilNormal: THREE.Texture | null = null;
function foil(): THREE.Texture {
  if (foilNormal) return foilNormal;
  const s = 256, hgt = new Float32Array(s * s);
  const rnd = (x: number, y: number) => { const n = Math.sin(x * 12.9898 + y * 78.233) * 43758.5453; return n - Math.floor(n); };
  for (let y = 0; y < s; y++) for (let x = 0; x < s; x++) {
    let v = 0, a = 1, f = 1 / 32;
    for (let o = 0; o < 4; o++, a *= 0.5, f *= 2) {
      const X = x * f, Y = y * f, xi = Math.floor(X), yi = Math.floor(Y), xf = X - xi, yf = Y - yi, P = s * f;
      const c = (i: number, j: number) => rnd(((xi + i) % P + P) % P, ((yi + j) % P + P) % P);
      v += a * ((c(0, 0) * (1 - xf) + c(1, 0) * xf) * (1 - yf) + (c(0, 1) * (1 - xf) + c(1, 1) * xf) * yf);
    }
    hgt[y * s + x] = Math.abs(v - 0.9);     // ridged: crinkles
  }
  const c = document.createElement("canvas");
  c.width = c.height = s;
  const g = c.getContext("2d")!, img = g.createImageData(s, s);
  for (let y = 0; y < s; y++) for (let x = 0; x < s; x++) {
    const dx = hgt[y * s + ((x + 1) % s)] - hgt[y * s + ((x - 1 + s) % s)];
    const dy = hgt[((y + 1) % s) * s + x] - hgt[((y - 1 + s) % s) * s + x];
    const nv = new THREE.Vector3(-dx * 6, -dy * 6, 1).normalize();
    const k = (y * s + x) * 4;
    img.data[k] = (nv.x * 0.5 + 0.5) * 255; img.data[k + 1] = (nv.y * 0.5 + 0.5) * 255; img.data[k + 2] = (nv.z * 0.5 + 0.5) * 255; img.data[k + 3] = 255;
  }
  g.putImageData(img, 0, 0);
  foilNormal = new THREE.CanvasTexture(c);
  foilNormal.wrapS = foilNormal.wrapT = THREE.RepeatWrapping;
  foilNormal.repeat.set(2, 2);
  return foilNormal;
}

/** Solar cells: dark blue cells with thin silver grid lines. */
function cellTexture(cols: number, rows: number): THREE.Texture {
  const t = canvasTexture(512, (g, s) => {
    g.fillStyle = "#c9ced8";
    g.fillRect(0, 0, s, s);
    const cw = s / cols, ch = s / rows;
    for (let i = 0; i < cols; i++) for (let j = 0; j < rows; j++) {
      const shade = 18 + ((i * 7 + j * 13) % 5) * 2;
      g.fillStyle = `rgb(${shade - 6},${shade + 4},${shade + 40})`;
      g.fillRect(i * cw + 1.5, j * ch + 1.5, cw - 3, ch - 3);
      g.fillStyle = "rgba(160,180,230,0.10)";
      g.fillRect(i * cw + 1.5, j * ch + 1.5, cw - 3, (ch - 3) * 0.35);
    }
  });
  t.anisotropy = 8;
  return t;
}

/** A believable small spacecraft: foil-wrapped bus, truss, solar wings, dish, thrusters. Starlink: flat bus + one long wing. */
export function satellite(name: string): THREE.Group {
  const g = new THREE.Group();
  const starlink = /STARLINK/i.test(name);
  const frame = new THREE.MeshStandardMaterial({ color: "#d6d9e0", metalness: 0.9, roughness: 0.35 });
  const dark = new THREE.MeshStandardMaterial({ color: "#2a2d33", metalness: 0.6, roughness: 0.5 });
  if (starlink) {
    const bus = new THREE.Mesh(new RoundedBoxGeometry(1.4, 0.16, 0.9, 2, 0.03), new THREE.MeshStandardMaterial({ color: "#8d939e", metalness: 0.85, roughness: 0.42 }));
    g.add(bus);
    const top = new THREE.Mesh(new THREE.BoxGeometry(1.36, 0.01, 0.86), dark);
    top.position.y = 0.085;
    g.add(top);
    const wing = new THREE.Mesh(new THREE.BoxGeometry(4.6, 0.02, 0.95), new THREE.MeshPhysicalMaterial({ map: cellTexture(28, 6), metalness: 0.35, roughness: 0.28, clearcoat: 0.6, clearcoatRoughness: 0.2 }));
    wing.position.set(3.05, 0.12, 0);
    g.add(wing);
    const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.025, 0.4, 8), frame);
    mast.rotation.z = Math.PI / 2;
    mast.position.set(0.85, 0.1, 0);
    g.add(mast);
    for (const z of [-0.3, 0.3]) {
      const ant = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.12, 0.03, 20), dark);
      ant.position.set(-0.4, -0.1, z);
      g.add(ant);
    }
  } else {
    const gold = new THREE.MeshStandardMaterial({ color: "#d8a94a", metalness: 1, roughness: 0.35, normalMap: foil(), normalScale: new THREE.Vector2(0.9, 0.9) });
    const bus = new THREE.Mesh(new RoundedBoxGeometry(1, 0.75, 0.75, 3, 0.05), gold);
    g.add(bus);
    const deck = new THREE.Mesh(new THREE.BoxGeometry(1.02, 0.04, 0.77), new THREE.MeshStandardMaterial({ color: "#e8e9ec", metalness: 0.2, roughness: 0.6 }));
    deck.position.y = 0.39;
    g.add(deck);
    const panelMat = new THREE.MeshPhysicalMaterial({ map: cellTexture(12, 5), metalness: 0.35, roughness: 0.28, clearcoat: 0.6, clearcoatRoughness: 0.2 });
    for (const side of [-1, 1]) {
      // yoke / truss
      for (const dz of [-0.12, 0.12]) {
        const rod = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.018, 0.55, 6), frame);
        rod.rotation.z = Math.PI / 2;
        rod.position.set(side * 0.77, 0, dz);
        g.add(rod);
      }
      const diag = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, 0.6, 6), frame);
      diag.rotation.set(0.42, 0, Math.PI / 2);
      diag.position.set(side * 0.77, 0, 0);
      g.add(diag);
      for (let k = 0; k < 2; k++) {   // two hinged panels per wing
        const p = new THREE.Mesh(new THREE.BoxGeometry(0.98, 0.025, 0.78), panelMat);
        p.position.set(side * (1.55 + k * 1.02), 0, 0);
        g.add(p);
        const rim = new THREE.Mesh(new THREE.BoxGeometry(1.0, 0.03, 0.03), frame);
        rim.position.set(side * (1.55 + k * 1.02), 0, 0.4);
        g.add(rim);
      }
    }
    // parabolic dish on a short mast
    const prof: THREE.Vector2[] = [];
    for (let i = 0; i <= 12; i++) { const r = (i / 12) * 0.32; prof.push(new THREE.Vector2(r, r * r * 1.6)); }
    const dish = new THREE.Mesh(new THREE.LatheGeometry(prof, 32), new THREE.MeshStandardMaterial({ color: "#f2f2f0", metalness: 0.1, roughness: 0.55, side: THREE.DoubleSide }));
    dish.position.set(0.18, 0.62, 0);
    dish.rotation.z = 0.5;
    g.add(dish);
    const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.02, 0.24, 8), frame);
    mast.position.set(0.12, 0.5, 0);
    g.add(mast);
    // small thrusters on the aft face
    for (const [y, z] of [[-0.25, -0.25], [-0.25, 0.25], [0.25, -0.25], [0.25, 0.25]]) {
      const noz = new THREE.Mesh(new THREE.ConeGeometry(0.045, 0.1, 12, 1, true), dark);
      noz.rotation.x = Math.PI / 2;
      noz.position.set(0, y, z > 0 ? 0.42 : -0.42);
      g.add(noz);
    }
  }
  g.scale.setScalar(starlink ? 0.0029 : 0.0032);
  return g;
}

/** A spent upper stage: white/grey cylinder with panel seams, an engine bell and a dark interstage ring. */
export function rocketBody(): THREE.Group {
  const g = new THREE.Group();
  const skin = canvasTexture(256, (c, s) => {
    c.fillStyle = "#d9dbe0"; c.fillRect(0, 0, s, s);
    c.fillStyle = "#b9bcc4"; for (let k = 1; k < 6; k++) c.fillRect(0, (k * s) / 6, s, 2);
    c.fillStyle = "#c8cad1"; for (let k = 1; k < 8; k++) c.fillRect((k * s) / 8, 0, 1.5, s);
    c.fillStyle = "rgba(60,60,70,0.15)"; c.fillRect(0, s * 0.42, s, s * 0.08);
  });
  const body = new THREE.Mesh(new THREE.CylinderGeometry(0.5, 0.5, 2.6, 40, 1), new THREE.MeshStandardMaterial({ map: skin, metalness: 0.35, roughness: 0.55 }));
  g.add(body);
  const ring = new THREE.Mesh(new THREE.CylinderGeometry(0.51, 0.51, 0.18, 40, 1, true), new THREE.MeshStandardMaterial({ color: "#2b2e35", metalness: 0.6, roughness: 0.5 }));
  ring.position.y = 1.2;
  g.add(ring);
  const dome = new THREE.Mesh(new THREE.SphereGeometry(0.5, 32, 16, 0, Math.PI * 2, 0, Math.PI / 2), new THREE.MeshStandardMaterial({ color: "#cfd2d8", metalness: 0.4, roughness: 0.5 }));
  dome.position.y = 1.3;
  g.add(dome);
  const prof: THREE.Vector2[] = [];
  for (let i = 0; i <= 14; i++) { const u = i / 14; prof.push(new THREE.Vector2(0.14 + 0.28 * u * u, -u * 0.7)); }
  const bell = new THREE.Mesh(new THREE.LatheGeometry(prof, 32), new THREE.MeshStandardMaterial({ color: "#5a4a3c", metalness: 0.85, roughness: 0.4, side: THREE.DoubleSide }));
  bell.position.y = -1.3;
  g.add(bell);
  return g;
}

/** A torn debris fragment: deformed icosahedron, dull metal, with a scrap of gold foil. */
export function debrisPiece(seed: number): THREE.Group {
  const g = new THREE.Group();
  const geo = new THREE.IcosahedronGeometry(0.6, 1);
  const p = geo.getAttribute("position") as THREE.BufferAttribute;
  const rnd = (k: number) => { const n = Math.sin(seed * 91.7 + k * 12.9898) * 43758.5453; return n - Math.floor(n); };
  for (let k = 0; k < p.count; k++) {
    const f = 0.55 + rnd(k) * 0.75;
    p.setXYZ(k, p.getX(k) * f * 1.4, p.getY(k) * f * 0.6, p.getZ(k) * f);
  }
  geo.computeVertexNormals();
  g.add(new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: "#8a8d93", metalness: 0.75, roughness: 0.6, flatShading: true })));
  const scrap = new THREE.Mesh(new THREE.PlaneGeometry(0.7, 0.45, 4, 3),
    new THREE.MeshStandardMaterial({ color: "#c99a3e", metalness: 1, roughness: 0.4, normalMap: foil(), side: THREE.DoubleSide }));
  const sp = scrap.geometry.getAttribute("position") as THREE.BufferAttribute;
  for (let k = 0; k < sp.count; k++) sp.setZ(k, (rnd(k + 50) - 0.5) * 0.25);
  scrap.geometry.computeVertexNormals();
  scrap.position.set(0.25, 0.25, 0.1);
  scrap.rotation.set(0.6, 0.3, 0.2);
  g.add(scrap);
  return g;
}

export type CraftKind = "satellite" | "rocket" | "debris";

/** Choose a model from the catalogue kind and name; the result is normalised to a span of 1 (userData.kind set). */
export function spacecraftFor(name: string, kind?: string | null, seed = 1): THREE.Group {
  const n = name.toUpperCase();
  const k: CraftKind = kind === "rocket" || /R\/B|ROCKET|BREEZE|CENTAUR|FREGAT/.test(n) ? "rocket"
    : kind === "debris" || /\bDEB\b|DEBRIS|FRAG/.test(n) ? "debris"
    : kind === "unknown" || /^OBJECT\b/.test(n) ? "debris"
    : "satellite";
  const model = k === "rocket" ? rocketBody() : k === "debris" ? debrisPiece(seed) : satellite(name);
  model.scale.setScalar(1);
  const box = new THREE.Box3().setFromObject(model);
  const span = Math.max(...box.getSize(new THREE.Vector3()).toArray()) || 1;
  model.scale.setScalar(1 / span);
  const wrap = new THREE.Group();
  wrap.add(model);
  wrap.userData.kind = k;
  return wrap;
}
