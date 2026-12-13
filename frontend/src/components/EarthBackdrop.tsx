// Decorative Earth seen from orbit, drawn behind every page (dark theme only).
// One full-screen WebGL quad: an orthographic sphere textured with Natural Earth II (public domain, shipped with
// Cesium), lit by the Sun, with procedural clouds, night-side city lights, ocean glint and an atmosphere rim.
// No libraries; ~30 fps cap; paused while the tab is hidden; a single still frame when reduced motion is requested.
import { useEffect, useRef } from "react";
import { Orrery } from "./orrery";

const VERT = `
attribute vec2 aPos;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); }
`;

const FRAG = `
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
uniform vec2 uCenter;   // sphere centre, device pixels, origin bottom-left
uniform float uR;       // sphere radius, device pixels
uniform float uTime;    // seconds
uniform float uLon0;    // longitude at the centre of the disc, radians
uniform float uFade;    // 0..1 fade-in
uniform vec2 uFlare;    // sunrise point on the limb, device pixels
uniform sampler2D uTex;

const float PI = 3.14159265;

float hash13(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.zyx + 31.32);
  return fract((p.x + p.y) * p.z);
}
float hash12(vec2 p) {
  vec3 q = fract(vec3(p.xyx) * 0.1031);
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}
float noise3(vec3 x) {
  vec3 i = floor(x);
  vec3 f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash13(i), hash13(i + vec3(1,0,0)), f.x),
                 mix(hash13(i + vec3(0,1,0)), hash13(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(hash13(i + vec3(0,0,1)), hash13(i + vec3(1,0,1)), f.x),
                 mix(hash13(i + vec3(0,1,1)), hash13(i + vec3(1,1,1)), f.x), f.y), f.z);
}
float fbm(vec3 p) {
  float v = 0.0, a = 0.5;
  for (int k = 0; k < 5; k++) { v += a * noise3(p); p = p * 2.03 + 17.1; a *= 0.5; }
  return v;
}

// the Sun just rising over the limb: hot core, soft halo and a thin horizontal (anamorphic) streak
vec3 sunrise(vec2 p) {
  vec2 q = p - uFlare;
  float r = length(q);
  float breathe = 1.0 + 0.06 * sin(uTime * 0.7);
  float core = exp(-r / (uR * 0.016)) * 1.5;
  float halo = exp(-r / (uR * 0.1)) * 0.38 * breathe;
  float streak = exp(-abs(q.y) / 1.6) * exp(-abs(q.x) / (uR * 0.32)) * 0.55;
  float rays = r < 0.5 ? 0.0 : pow(abs(sin(atan(q.y, q.x) * 6.0 + uTime * 0.05)), 18.0) * exp(-r / (uR * 0.06)) * 0.35;
  return vec3(1.0, 0.93, 0.82) * core + vec3(0.55, 0.72, 1.0) * halo + vec3(0.7, 0.82, 1.0) * streak + vec3(1.0, 0.9, 0.75) * rays;
}

void main() {
  vec2 d = (gl_FragCoord.xy - uCenter) / uR;
  vec3 fl = sunrise(gl_FragCoord.xy);
  float r2 = dot(d, d);
  vec3 sun = normalize(vec3(0.95, 0.32, 0.12));

  if (r2 > 1.0) {
    // atmosphere glow outside the limb, brighter towards the Sun
    float r = sqrt(r2);
    float px = (r - 1.0) * uR;
    float side = clamp(dot(normalize(d), normalize(sun.xy)) * 0.55 + 0.55, 0.15, 1.0);
    float g = (exp(-px / 10.0) * 0.9 + exp(-px / 70.0) * 0.35) * side;
    vec3 c = vec3(0.32, 0.6, 1.0) * g;
    c += fl;
    gl_FragColor = vec4(c, clamp(max(g, max(fl.r, max(fl.g, fl.b))), 0.0, 1.0)) * uFade;
    return;
  }

  vec3 n = vec3(d, sqrt(1.0 - r2));                 // view space, z towards the viewer
  float tilt = radians(-36.0);                      // camera below the equator plane: the visible cap shows ~10-55 deg N
  vec3 e = vec3(n.x, n.y * cos(tilt) + n.z * sin(tilt), -n.y * sin(tilt) + n.z * cos(tilt));
  float lon = atan(e.x, e.z) + uLon0;
  float lat = asin(clamp(e.y, -1.0, 1.0));
  vec2 uv = vec2(fract(lon / (2.0 * PI) + 0.5), 0.5 - lat / PI);
  vec3 day = texture2D(uTex, uv).rgb;

  float diff = dot(n, sun);
  float dayAmt = smoothstep(-0.12, 0.45, diff);
  float nightAmt = 1.0 - smoothstep(-0.3, 0.06, diff);
  float ocean = step(max(day.r, day.g) * 1.12, day.b);

  // clouds drift slowly eastward on the rotating globe
  vec3 ce = vec3(cos(lat) * sin(lon + uTime * 0.004), sin(lat), cos(lat) * cos(lon + uTime * 0.004));
  float cl = fbm(ce * 3.2 + vec3(0.0, uTime * 0.003, 0.0));
  cl = smoothstep(0.5, 0.8, cl + 0.12 * fbm(ce * 9.0));
  cl *= 1.0 - 0.6 * smoothstep(0.0, 0.25, abs(lat) - 1.15);

  // city lights: sparse points on land, clustered by a low-frequency "population" field, mostly 0-60 deg N
  vec3 ge = vec3(cos(lat) * sin(lon), sin(lat), cos(lat) * cos(lon));
  float pop = smoothstep(0.45, 0.75, fbm(ge * 5.0 + 3.7)) * smoothstep(-0.55, 0.1, lat) * (1.0 - smoothstep(1.0, 1.15, lat));
  // scattered in 3-D (no latitude rows): two densities, each point with its own brightness
  float lights = 0.0;
  for (int k = 0; k < 2; k++) {
    float sc = k == 0 ? 160.0 : 330.0;
    vec3 p = ge * sc + float(k) * 41.0;
    vec3 cell = floor(p);
    vec3 off = vec3(hash13(cell), hash13(cell + 7.3), hash13(cell + 13.7));
    float dist = length(fract(p) - off);
    float on = step(1.0 - pop * (k == 0 ? 0.75 : 0.95), hash13(cell + 19.1));
    lights += on * exp(-dist * dist * (k == 0 ? 30.0 : 55.0)) * (0.5 + hash13(cell + 3.1));
  }
  lights += pop * 0.14;
  lights *= (1.0 - ocean);

  vec3 col = day * (0.035 + 1.05 * dayAmt);
  col = mix(col, vec3(0.97, 0.98, 1.0) * (0.03 + 1.0 * dayAmt), cl * 0.9);
  col += vec3(1.0, 0.7, 0.32) * lights * nightAmt * (1.0 - cl * 0.75) * 1.8;

  vec3 h = normalize(sun + vec3(0.0, 0.0, 1.0));
  col += vec3(1.0, 0.93, 0.8) * pow(max(dot(n, h), 0.0), 70.0) * ocean * (1.0 - cl) * 0.55;

  float rim = pow(1.0 - n.z, 2.2);
  col = mix(col, vec3(0.3, 0.58, 1.0) * (0.2 + 0.9 * dayAmt), clamp(rim * 0.75, 0.0, 1.0));
  // thin twilight band along the terminator
  col += vec3(0.9, 0.45, 0.2) * exp(-pow(diff * 9.0, 2.0)) * 0.06;

  gl_FragColor = vec4(col * 0.85 + fl, 1.0) * uFade;
}
`;

function compile(gl: WebGLRenderingContext, type: number, src: string): WebGLShader {
  const s = gl.createShader(type)!;
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) ?? "shader error");
  return s;
}

export function EarthBackdrop() {
  const ref = useRef<HTMLCanvasElement>(null);
  const backRef = useRef<HTMLCanvasElement>(null);
  const frontRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas || !backRef.current || !frontRef.current) return;
    const orrery = new Orrery(backRef.current, frontRef.current);
    const gl = canvas.getContext("webgl", { antialias: false, premultipliedAlpha: true, alpha: true, powerPreference: "low-power" });
    if (!gl) return; // no WebGL: the CSS horizon glow remains

    let raf = 0;
    let disposed = false;
    try {
      const prog = gl.createProgram()!;
      gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, VERT));
      gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, FRAG));
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog) ?? "link error");
      gl.useProgram(prog);

      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
      const aPos = gl.getAttribLocation(prog, "aPos");
      gl.enableVertexAttribArray(aPos);
      gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

      const u = (name: string) => gl.getUniformLocation(prog, name);
      const uCenter = u("uCenter"), uR = u("uR"), uTime = u("uTime"), uLon0 = u("uLon0"), uFade = u("uFade"), uFlare = u("uFlare");

      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

      let reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      // slow-machine guard: if frames arrive slower than ~20 fps (software WebGL, weak GPU), keep one still frame
      const gaps: number[] = [];
      let prevFrame = 0;
      const start = performance.now();
      let loadedAt = 0;
      let last = 0;

      const resize = () => {
        const dpr = Math.min(window.devicePixelRatio || 1, 1.25);
        const w = Math.round(canvas.clientWidth * dpr);
        const h = Math.round(canvas.clientHeight * dpr);
        if (canvas.width !== w || canvas.height !== h) {
          canvas.width = w;
          canvas.height = h;
        }
        gl.viewport(0, 0, w, h);
        // a large Earth whose limb crosses the lower part of the screen, slightly right of centre
        const R = Math.max(w * 0.8, h * 0.95);
        const top = h * 0.6; // distance from the top of the screen to the limb
        gl.uniform2f(uCenter, w * 0.6, h - (top + R));
        gl.uniform1f(uR, R);
        // sunrise just outside the limb, towards the right of the screen
        const cx = w * 0.6, cy = h - (top + R);
        const cosA = Math.min(0.999, (w * 0.965 - cx) / R); // right of the content column on wide screens
        gl.uniform2f(uFlare, cx + R * 1.003 * cosA, cy + R * 1.003 * Math.sqrt(1 - cosA * cosA));
      };

      const draw = (now: number) => {
        if (disposed) return;
        if (!reduced) raf = requestAnimationFrame(draw);
        if (prevFrame && gaps.length < 40) {
          gaps.push(now - prevFrame);
          if (gaps.length === 40) {
            const median = [...gaps].sort((a, b) => a - b)[20];
            if (median > 50) {
              reduced = true;
              cancelAnimationFrame(raf);
            }
          }
        }
        prevFrame = now;
        if (!reduced && now - last < 33) return; // ~30 fps is plenty for a slow globe
        last = now;
        const t = (now - start) / 1000;
        resize();
        // India near the centre of the view, rotating one turn every 10 minutes
        const lon0 = (88 * Math.PI) / 180 + (reduced ? 0 : (t * 2 * Math.PI) / 600);
        const fade = reduced ? 1 : Math.min(1, (now - loadedAt) / 1500);
        gl.uniform1f(uTime, reduced ? 0 : t);
        gl.uniform1f(uLon0, lon0);
        gl.uniform1f(uFade, fade);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        // planets behind the globe and the mission-control overlay on it share the globe's clock
        orrery.draw(reduced ? 0 : t, lon0, fade);
      };

      const img = new Image();
      img.onload = () => {
        if (disposed) return;
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, img);
        loadedAt = performance.now();
        raf = requestAnimationFrame(draw);
        // planets are painted after the globe appears; a still frame is redrawn as each one is ready
        orrery.prepare(() => reduced && !disposed && requestAnimationFrame(draw));
      };
      img.src = "/textures/earth-day.jpg";

      const onVisibility = () => {
        cancelAnimationFrame(raf);
        if (!document.hidden && img.complete && !disposed) raf = requestAnimationFrame(draw);
      };
      const onResize = () => reduced && img.complete && requestAnimationFrame(draw);
      document.addEventListener("visibilitychange", onVisibility);
      window.addEventListener("resize", onResize);
      return () => {
        disposed = true;
        cancelAnimationFrame(raf);
        document.removeEventListener("visibilitychange", onVisibility);
        window.removeEventListener("resize", onResize);
        gl.getExtension("WEBGL_lose_context")?.loseContext();
      };
    } catch {
      return; // shader failure: keep the CSS horizon
    }
  }, []);

  return (
    <>
      <canvas ref={backRef} className="earth-canvas" aria-hidden="true" />
      <canvas ref={ref} className="earth-canvas" aria-hidden="true" />
      <canvas ref={frontRef} className="earth-canvas" aria-hidden="true" />
    </>
  );
}
