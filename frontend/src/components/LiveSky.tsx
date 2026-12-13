// Live sky: every active satellite around a 3-D Earth (CesiumJS, loaded on demand), positioned by this project's SGP4
// engine from today's CelesTrak elements. The API sends Earth-fixed positions on a time grid; the globe interpolates
// between grid points, so the dots move at real time or fast-forwarded. Click a dot for its details and predicted
// close approaches.
import * as Cesium from "cesium";
import "cesium/Build/Cesium/Widgets/widgets.css";
import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { useLocation, useNavigate } from "react-router";
import { api, type LiveSatellite, type LiveSatellites, type PositionWindow } from "../api";
import { fmtDate, fmtInt } from "../lib/format";
import { cssVar, useResolvedTheme } from "../lib/theme";
import { REGIME_COLOUR, REGIME_HELP, REGIME_VAR, REGIMES } from "./OrbitRegime";
import { SatelliteDetails, type ScreenPair } from "./SatelliteDetails";
import { Card, ErrorBox, inputClass, Notice, secondaryButton } from "./ui";

const STEPS = 16; // grid points per positions request
const SPEEDS = [1, 10, 60] as const;
type Speed = (typeof SPEEDS)[number];
const stepMsFor = (speed: Speed) => (speed >= 60 ? 120_000 : 60_000); // straight lines between grid points err < 4 km
const tickMsFor = (speed: Speed) => (speed === 1 ? 1000 : 100);
const NEAR_ALT_M = 2.2e7;
const FAR_ALT_M = 1.3e8; // far enough to see the geostationary ring
const RETRY_MS = 15_000;
const GLOBE_HEIGHT = "h-[440px] sm:h-[580px]";
const QUICK = [
  { id: 25544, label: "ISS" },
  { id: 48274, label: "Tiangong" },
  { id: 20580, label: "Hubble" },
];
// what each object is (Space-Track's full catalogue); active satellites keep their orbit-type colour
const KINDS = [
  { key: "active", label: "Active satellites", help: "Payloads in service, coloured by orbit type" },
  { key: "inactive", label: "Dead satellites", help: "Payloads no longer in service, or of unknown status" },
  { key: "rocket", label: "Rocket bodies", help: "Spent upper stages left in orbit" },
  { key: "debris", label: "Debris", help: "Fragments from break-ups, collisions and missions" },
  { key: "unknown", label: "Unknown", help: "Objects the catalogue has not identified" },
];
const KIND_LABEL: Record<string, string> = Object.fromEntries(KINDS.map((k) => [k.key, k.label]));
const KIND_VAR: Record<string, string> = { inactive: "--ink-2", rocket: "--series-4", debris: "--series-8", unknown: "--ink-2" };
const KIND_SIZE: Record<string, number> = { inactive: 1.6, rocket: 1.8, debris: 1.3, unknown: 1.3 };
const colourVar = (kind: string | undefined, regime: string) => (kind && kind !== "active" ? KIND_VAR[kind] : REGIME_VAR[regime]) ?? "--ink-2";
const kindNote = (kind: string | undefined) => (kind && kind !== "active" ? ` · ${KIND_LABEL[kind] ?? kind}` : "");

interface Windows {
  cur: PositionWindow | null;
  next: PositionWindow | null;
  pending: boolean;
  retryAt: number;
}
interface SceneParts {
  pts: Cesium.PointPrimitive[];
  mark: Cesium.PointPrimitive;
  label: Cesium.Label;
}

const errorText = (e: unknown) => (e instanceof Error ? e.message : String(e));
const homeLon = () => Math.max(-180, Math.min(180, -new Date().getTimezoneOffset() / 4)); // the viewer's time zone
const clockText = (ms: number) => new Date(ms).toISOString().slice(0, 19).replace("T", " ");

// Cesium colours of CSS variables in the current theme, each read once
function colourCache(): (name: string) => Cesium.Color {
  const seen = new Map<string, Cesium.Color>();
  return (name) => {
    let c = seen.get(name);
    if (!c) seen.set(name, (c = Cesium.Color.fromCssColorString(cssVar(name))));
    return c;
  };
}

function offsetText(ms: number): string {
  const mins = Math.round(Math.abs(ms) / 60_000);
  if (mins < 1) return "";
  const h = Math.floor(mins / 60);
  const text = h >= 24 ? `${Math.floor(h / 24)} d ${h % 24} h` : h ? `${h} h ${mins % 60} min` : `${mins} min`;
  return `${text} ${ms > 0 ? "ahead of" : "behind"} now`;
}

const ALERT_RED = Cesium.Color.fromCssColorString("#ff3b3b");

export default function LiveSky({ onScreenPair, simple = false, highlight, onCatalogue }: {
  onScreenPair: ScreenPair;
  simple?: boolean; // the demo home page: globe, search and the selected object only
  highlight?: number[]; // NORAD IDs drawn large and red (Manoeuvre-level pairs)
  onCatalogue?: (c: LiveSatellites) => void;
}) {
  const hlKey = (highlight ?? []).join(",");
  const onCatRef = useRef(onCatalogue);
  onCatRef.current = onCatalogue;
  const host = useRef<HTMLDivElement>(null);
  const widgetRef = useRef<Cesium.CesiumWidget | null>(null);
  const partsRef = useRef<SceneParts | null>(null);
  const [ready, setReady] = useState(false);
  const [failed, setFailed] = useState<string | null>(null);
  const [cat, setCat] = useState<LiveSatellites | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [feedError, setFeedError] = useState<string | null>(null);
  const [drawn, setDrawn] = useState(false);
  const [speed, setSpeedState] = useState<Speed>(1);
  const [hidden, setHidden] = useState<string[]>([]);
  const [selected, setSelected] = useState<number | null>(null); // NORAD ID
  const [details, setDetails] = useState<LiveSatellite | null>(null);
  const [detailsError, setDetailsError] = useState<string | null>(null);
  const [simMs, setSimMs] = useState(() => Date.now());
  const [hover, setHover] = useState<{ x: number; y: number; name: string; regime: string } | null>(null);
  const [query, setQuery] = useState("");
  const [showMatches, setShowMatches] = useState(false);
  const theme = useResolvedTheme();

  // simulated time = anchor + elapsed wall time x speed
  const sim = useRef({ anchorSim: Date.now(), anchorWall: performance.now(), speed: 1 as Speed });
  const simNow = useCallback(() => sim.current.anchorSim + (performance.now() - sim.current.anchorWall) * sim.current.speed, []);
  const win = useRef<Windows>({ cur: null, next: null, pending: false, retryAt: 0 });
  const visRef = useRef<Uint8Array | null>(null); // 0 where the object's orbit type or kind is hidden
  const redraw = useRef<() => void>(() => undefined);
  const selectedIdx = useRef(-1);
  const selectedRef = useRef<number | null>(null);
  const drawnRef = useRef(false);
  const refreshing = useRef(false);

  const idIndex = useMemo(() => new Map((cat?.norad_ids ?? []).map((id, i) => [id, i])), [cat]);
  const counts = useMemo(() => {
    const c: Record<string, number> = {};
    cat?.regimes.forEach((r) => (c[r] = (c[r] ?? 0) + 1));
    cat?.kinds.forEach((k) => (c[k] = (c[k] ?? 0) + 1));
    return c;
  }, [cat]);

  const loadCatalogue = useCallback(async () => {
    setLoadError(null);
    try {
      const c = await api.liveSatellites();
      setCat(c);
      onCatRef.current?.(c);
    } catch (e) {
      setLoadError(errorText(e));
    }
  }, []);

  useEffect(() => {
    void loadCatalogue();
  }, [loadCatalogue]);

  // the Cesium widget lives as long as the component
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
        requestRenderMode: true,
        maximumRenderTimeChange: Infinity,
      });
    } catch (e) {
      setFailed(errorText(e));
      return;
    }
    const scene = widget.scene;
    scene.globe.enableLighting = true; // day and night at the simulated time
    widget.clock.shouldAnimate = false; // the tick below sets the time
    widget.clock.currentTime = Cesium.JulianDate.now();
    scene.screenSpaceCameraController.minimumZoomDistance = 6.0e5;
    scene.screenSpaceCameraController.maximumZoomDistance = 2.6e8;
    widget.camera.setView({ destination: Cesium.Cartesian3.fromDegrees(homeLon(), 15, NEAR_ALT_M) });
    widgetRef.current = widget;
    setReady(true);
    return () => {
      widgetRef.current = null;
      partsRef.current = null;
      setReady(false);
      if (!widget.isDestroyed()) widget.destroy();
    };
  }, [onCatalogue]);

  // one point per satellite, moved by a timer that interpolates the positions feed
  useEffect(() => {
    const widget = widgetRef.current;
    if (!ready || !widget || !cat) return;
    const scene = widget.scene;
    const n = cat.count;
    const colour = colourCache();
    const points = new Cesium.PointPrimitiveCollection({ blendOption: Cesium.BlendOption.OPAQUE });
    const scale = new Cesium.NearFarScalar(5.0e6, 1.9, 2.2e7, 1.0); // ~3.4 px close up, 1.8 px from the default view out
    const pts: Cesium.PointPrimitive[] = new Array(n);
    for (let j = 0; j < n; j++) {
      pts[j] = points.add({ id: j, show: false, pixelSize: KIND_SIZE[cat.kinds[j]] ?? 1.8, color: colour(colourVar(cat.kinds[j], cat.regimes[j])), scaleByDistance: scale });
    }
    const markers = new Cesium.PointPrimitiveCollection();
    const mark = markers.add({ id: "selected", show: false, pixelSize: 11, color: Cesium.Color.WHITE, outlineColor: Cesium.Color.BLACK, outlineWidth: 3 });
    const labels = new Cesium.LabelCollection();
    const label = labels.add({
      position: Cesium.Cartesian3.ZERO, show: false, text: "", font: "600 13px system-ui, sans-serif", fillColor: Cesium.Color.WHITE, outlineColor: Cesium.Color.BLACK,
      outlineWidth: 3, style: Cesium.LabelStyle.FILL_AND_OUTLINE, pixelOffset: new Cesium.Cartesian2(12, -12),
    });
    scene.primitives.add(points);
    scene.primitives.add(markers);
    scene.primitives.add(labels);
    partsRef.current = { pts, mark, label };
    win.current = { cur: null, next: null, pending: false, retryAt: 0 };
    drawnRef.current = false;
    setDrawn(false);

    let stopped = false;
    let timer = 0;
    const tmp = new Cesium.Cartesian3();

    const load = (startMs: number, stepMs: number, replace: boolean) => {
      win.current.pending = true;
      api.livePositions(new Date(startMs).toISOString(), stepMs / 1000, STEPS)
        .then((w) => {
          if (stopped) return;
          if (w.catalog !== cat.catalog || w.count !== n || w.data.length !== w.steps * n * 3) {
            void loadCatalogue(); // the API has moved on to newer elements: rebuild with its new list
            return;
          }
          if (replace) {
            win.current.cur = w;
            win.current.next = null;
          } else win.current.next = w;
          setFeedError(null);
        })
        .catch((e) => {
          if (stopped) return;
          win.current.retryAt = performance.now() + RETRY_MS;
          setFeedError(errorText(e));
        })
        .finally(() => {
          win.current.pending = false;
        });
    };

    const frame = (t: number) => {
      const W = win.current;
      const stepMs = stepMsFor(sim.current.speed);
      const covers = (w: PositionWindow | null): w is PositionWindow => !!w && t >= w.startMs && t <= w.startMs + (w.steps - 1) * w.stepMs;
      if (!covers(W.cur) && covers(W.next)) {
        W.cur = W.next;
        W.next = null;
      }
      const w = covers(W.cur) ? W.cur : null;
      if (!W.pending && performance.now() >= W.retryAt) {
        if (!w || w.stepMs !== stepMs) load(Math.floor(t / stepMs) * stepMs, stepMs, true);
        else if (!W.next && t > w.startMs + 0.6 * (w.steps - 1) * w.stepMs) load(w.startMs + (w.steps - 1) * w.stepMs, stepMs, false);
      }
      if (!w) return;
      const d = w.data;
      const fi = (t - w.startMs) / w.stepMs;
      const i = Math.min(Math.max(Math.floor(fi), 0), w.steps - 2);
      const f = Math.min(Math.max(fi - i, 0), 1);
      const a0 = i * n * 3;
      const b0 = a0 + n * 3;
      const vis = visRef.current?.length === n ? visRef.current : null;
      for (let j = 0; j < n; j++) {
        const p = pts[j];
        if (vis && !vis[j]) {
          if (p.show) p.show = false;
          continue;
        }
        const a = a0 + j * 3;
        const b = b0 + j * 3;
        const x = d[a] + (d[b] - d[a]) * f;
        const y = d[a + 1] + (d[b + 1] - d[a + 1]) * f;
        const z = d[a + 2] + (d[b + 2] - d[a + 2]) * f;
        if (!Number.isFinite(x + y + z)) {
          if (p.show) p.show = false; // SGP4 could not propagate it
          continue;
        }
        tmp.x = x * 1000;
        tmp.y = y * 1000;
        tmp.z = z * 1000;
        p.position = tmp;
        if (!p.show) p.show = true;
      }
      const s = selectedIdx.current;
      const on = s >= 0 && s < n && pts[s].show;
      if (on) {
        mark.position = pts[s].position;
        label.position = pts[s].position;
      }
      mark.show = on;
      label.show = on;
      widget.clock.currentTime = Cesium.JulianDate.fromDate(new Date(t), widget.clock.currentTime);
      scene.requestRender();
      if (!drawnRef.current) {
        drawnRef.current = true;
        setDrawn(true);
      }
    };

    const loop = () => {
      if (stopped) return;
      frame(simNow());
      timer = window.setTimeout(loop, tickMsFor(sim.current.speed));
    };
    loop();
    redraw.current = () => void (stopped || frame(simNow()));
    return () => {
      stopped = true;
      redraw.current = () => undefined;
      window.clearTimeout(timer);
      partsRef.current = null;
      if (widget.isDestroyed()) return;
      scene.primitives.remove(points);
      scene.primitives.remove(markers);
      scene.primitives.remove(labels);
      scene.requestRender();
    };
  }, [ready, cat, simNow, loadCatalogue]);

  // colours follow the theme
  useEffect(() => {
    const parts = partsRef.current;
    if (!parts || !cat) return;
    const colour = colourCache();
    const hot = new Set(hlKey ? hlKey.split(",").map(Number) : []);
    parts.pts.forEach((p, j) => {
      const red = hot.has(cat.norad_ids[j]);
      p.color = red ? ALERT_RED : colour(colourVar(cat.kinds[j], cat.regimes[j]));
      p.pixelSize = red ? 6 : (KIND_SIZE[cat.kinds[j]] ?? 1.8);
    });
    const s = selectedIdx.current;
    if (s >= 0) parts.mark.outlineColor = colour(colourVar(cat.kinds[s], cat.regimes[s]));
    widgetRef.current?.scene.requestRender();
  }, [theme, cat, ready, hlKey]);

  useEffect(() => {
    if (!cat) return;
    const vis = new Uint8Array(cat.count);
    for (let j = 0; j < cat.count; j++) vis[j] = hidden.includes(cat.regimes[j]) || hidden.includes(cat.kinds[j]) ? 0 : 1;
    visRef.current = hidden.length ? vis : null;
    redraw.current(); // show the change now, not at the next tick
  }, [hidden, cat]);

  // the selected satellite: marker, label and its details
  useEffect(() => {
    selectedRef.current = selected;
    const idx = selected !== null ? (idIndex.get(selected) ?? -1) : -1;
    selectedIdx.current = idx;
    const parts = partsRef.current;
    if (parts && cat && idx >= 0) {
      parts.label.text = cat.names[idx];
      parts.mark.outlineColor = Cesium.Color.fromCssColorString(cssVar(colourVar(cat.kinds[idx], cat.regimes[idx])));
    }
    widgetRef.current?.scene.requestRender();
  }, [selected, cat, idIndex, ready]);

  useEffect(() => {
    setDetails(null);
    setDetailsError(null);
    if (selected === null) return;
    let live = true;
    api.liveSatellite(selected, new Date(simNow()).toISOString())
      .then((d) => live && setDetails(d))
      .catch((e) => live && setDetailsError(errorText(e)));
    return () => {
      live = false;
    };
  }, [selected, simNow]);

  // the displayed clock, and the selected satellite's track once the dot nears its end
  useEffect(() => {
    const id = window.setInterval(() => setSimMs(simNow()), 1000);
    return () => window.clearInterval(id);
  }, [simNow]);

  useEffect(() => {
    if (!details || refreshing.current) return;
    const t0 = Date.parse(details.track.start_utc);
    const span = details.track.step_s * 1000 * (details.track.alt_km.length - 1);
    if (simMs >= t0 && simMs <= t0 + 0.8 * span) return;
    refreshing.current = true;
    api.liveSatellite(details.norad_id, new Date(simMs).toISOString())
      .then((d) => selectedRef.current === d.norad_id && setDetails(d))
      .catch(() => undefined)
      .finally(() => (refreshing.current = false));
  }, [simMs, details]);

  // the selected satellite's next orbit
  useEffect(() => {
    const widget = widgetRef.current;
    if (!ready || !widget || !details) return;
    const lines = new Cesium.PolylineCollection();
    const idx = idIndex.get(details.norad_id);
    const colour = Cesium.Color.fromCssColorString(cssVar(colourVar(idx !== undefined ? cat?.kinds[idx] : undefined, details.orbit.regime))).withAlpha(0.85);
    lines.add({
      positions: details.track.ecef_km.map(([x, y, z]) => new Cesium.Cartesian3(x * 1000, y * 1000, z * 1000)),
      width: 1.5,
      material: Cesium.Material.fromType("Color", { color: colour }),
    });
    widget.scene.primitives.add(lines);
    widget.scene.requestRender();
    return () => {
      if (widget.isDestroyed()) return;
      widget.scene.primitives.remove(lines);
      widget.scene.requestRender();
    };
  }, [details, ready, theme, idIndex, cat]);

  const flyTo = useCallback((idx: number) => {
    const widget = widgetRef.current;
    const p = partsRef.current?.pts[idx];
    if (!widget || !p || !p.show) return;
    const r = Cesium.Cartesian3.magnitude(p.position);
    const dest = Cesium.Cartesian3.multiplyByScalar(p.position, (r + 9.0e6) / r, new Cesium.Cartesian3());
    widget.camera.flyTo({ destination: dest, duration: 1.6 });
  }, []);

  const select = useCallback((id: number, fly = false) => {
    setSelected(id);
    setShowMatches(false);
    const idx = idIndex.get(id);
    if (fly && idx !== undefined) window.setTimeout(() => flyTo(idx), 50);
  }, [idIndex, flyTo]);

  // a link such as /?sat=25544 (from an alert) selects that object once the catalogue is drawn, on every new link
  const loc = useLocation();
  const navigate = useNavigate();
  const linked = useRef("");
  useEffect(() => {
    if (!drawn) return;
    const want = Number(new URLSearchParams(loc.search).get("sat"));
    const key = `${loc.key}${loc.search}`;
    if (!want || linked.current === key || !idIndex.has(want)) return;
    linked.current = key;
    select(want, true);
    host.current?.scrollIntoView({ behavior: "smooth", block: "center" });
  }, [drawn, idIndex, select, loc]);

  // click a dot to select it; hover for its name
  useEffect(() => {
    const widget = widgetRef.current;
    if (!ready || !widget || !cat) return;
    const scene = widget.scene;
    const handler = new Cesium.ScreenSpaceEventHandler(scene.canvas);
    const pickIndex = (pos: Cesium.Cartesian2): number | null => {
      const picked = scene.pick(pos, 10, 10);
      return picked && typeof picked.id === "number" ? picked.id : null;
    };
    handler.setInputAction((e: Cesium.ScreenSpaceEventHandler.PositionedEvent) => {
      const j = pickIndex(e.position);
      if (j !== null) navigate(`/satellite/${cat.norad_ids[j]}`);
    }, Cesium.ScreenSpaceEventType.LEFT_CLICK);
    let latest: Cesium.Cartesian2 | null = null;
    let pending = 0;
    handler.setInputAction((e: Cesium.ScreenSpaceEventHandler.MotionEvent) => {
      latest = Cesium.Cartesian2.clone(e.endPosition);
      if (pending) return;
      pending = window.setTimeout(() => {
        pending = 0;
        if (!latest || widget.isDestroyed()) return;
        const j = pickIndex(latest);
        scene.canvas.style.cursor = j === null ? "" : "pointer";
        setHover(j === null ? null : { x: latest.x, y: latest.y, name: cat.names[j], regime: cat.regimes[j] + kindNote(cat.kinds[j]) });
      }, 90);
    }, Cesium.ScreenSpaceEventType.MOUSE_MOVE);
    return () => {
      window.clearTimeout(pending);
      handler.destroy();
    };
  }, [ready, cat, navigate, select]);

  const setSpeed = (s: Speed) => {
    sim.current = { anchorSim: simNow(), anchorWall: performance.now(), speed: s };
    setSpeedState(s);
  };
  const resetClock = () => {
    sim.current = { anchorSim: Date.now(), anchorWall: performance.now(), speed: sim.current.speed };
    setSimMs(Date.now());
  };
  const view = (altM: number) => {
    const widget = widgetRef.current;
    if (!widget) return;
    const carto = Cesium.Cartographic.fromCartesian(widget.camera.position);
    const lon = carto ? Cesium.Math.toDegrees(carto.longitude) : homeLon();
    widget.camera.flyTo({ destination: Cesium.Cartesian3.fromDegrees(lon, 15, altM), duration: 1.4 });
  };
  const toggleRegime = (r: string) => setHidden((h) => (h.includes(r) ? h.filter((x) => x !== r) : [...h, r]));

  const matches = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!cat || q.length < 2) return [];
    const starts: number[] = [];
    const contains: number[] = [];
    const digits = /^\d+$/.test(q);
    for (let j = 0; j < cat.count && starts.length < 8; j++) {
      const name = cat.names[j].toLowerCase();
      if (digits && String(cat.norad_ids[j]).startsWith(q)) starts.push(j);
      else if (name.startsWith(q)) starts.push(j);
      else if (contains.length < 8 && name.includes(q)) contains.push(j);
    }
    return [...starts, ...contains].slice(0, 8);
  }, [cat, query]);

  const search = (e: FormEvent) => {
    e.preventDefault();
    if (matches.length && cat) select(cat.norad_ids[matches[0]], true);
  };

  const selIdx = selected !== null ? idIndex.get(selected) : undefined;
  const selName = selIdx !== undefined && cat ? cat.names[selIdx] : null;
  const selColour = details ? `var(${colourVar(selIdx !== undefined ? cat?.kinds[selIdx] : undefined, details.orbit.regime)})` : "var(--ink)";
  const offset = offsetText(simMs - Date.now());

  if (failed)
    return (
      <Card className="mb-6">
        <h2 className="text-base font-semibold">Live sky</h2>
        <div className="mt-3">
          <Notice tone="warning" title="3-D view unavailable">
            The live globe needs WebGL, which this browser could not start ({failed}). The tools below work without it.
          </Notice>
        </div>
      </Card>
    );

  return (
    <Card className="mb-6">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="text-base font-semibold">Live sky</h2>
        <span className="rounded-full border border-line px-2 py-0.5 text-xs text-ink-2">
          {cat ? `${fmtInt(cat.count)} ${cat.full_catalogue ? "tracked objects · Space-Track" : "active satellites · CelesTrak"} · Last updated: ${fmtDate(cat.fetched_utc)}` : "Public orbit data"}
        </span>
      </div>
      {!simple && <p className="mt-0.5 text-sm text-ink-2">
        {cat?.full_catalogue ? "Every object tracked in orbit, debris and rocket bodies included" : "Every active satellite in orbit"}, positioned by this project's SGP4 engine from today's public elements. Drag to turn the Earth, scroll to zoom, and click a dot for its details and its predicted close approaches.
      </p>}
      {simple && <p className="mt-0.5 text-sm text-ink-2"><span className="font-semibold" style={{ color: "#ff3b3b" }}>●</span> Red: objects in a Manoeuvre-level close approach in the next 48 h. Click any dot for details.</p>}
      {!simple && cat?.hint && (
        <div className="mt-3">
          <Notice title="Active satellites only">{cat.hint}</Notice>
        </div>
      )}

      <div className="mt-3 flex flex-wrap items-center gap-3">
        <form onSubmit={search} className="relative" role="search">
          <input
            className={`${inputClass} w-64`}
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setShowMatches(true);
            }}
            onFocus={() => setShowMatches(true)}
            onBlur={() => window.setTimeout(() => setShowMatches(false), 150)}
            onKeyDown={(e) => e.key === "Escape" && setShowMatches(false)}
            placeholder="Find a satellite: name or NORAD ID"
            aria-label="Find a satellite by name or NORAD ID"
            disabled={!cat}
          />
          {showMatches && matches.length > 0 && cat && (
            <ul className="panel absolute left-0 top-full z-20 mt-1 w-80 overflow-hidden py-1 text-sm" role="listbox" aria-label="Matching satellites">
              {matches.map((j) => (
                <li key={cat.norad_ids[j]} role="option" aria-selected={false}>
                  <button
                    type="button"
                    className="flex w-full items-center justify-between gap-2 px-3 py-1.5 text-left hover:bg-[color-mix(in_srgb,var(--series-1)_10%,transparent)]"
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={() => select(cat.norad_ids[j], true)}
                  >
                    <span className="truncate">{cat.names[j]}</span>
                    <span className="shrink-0 text-xs text-ink-2">{cat.norad_ids[j]} · {cat.regimes[j]}{kindNote(cat.kinds[j])}</span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </form>
        {!simple && <div className="flex flex-wrap gap-1.5">
          {QUICK.filter((q) => idIndex.has(q.id)).map((q) => (
            <button key={q.id} type="button" className="rounded-full border border-line px-2.5 py-1 text-xs text-ink-2 hover:text-ink" onClick={() => select(q.id, true)}>
              {q.label}
            </button>
          ))}
        </div>}
        {!simple && <div className="ml-auto flex flex-wrap items-center gap-2">
          <div className="segmented flex text-xs" role="group" aria-label="Clock speed">
            {SPEEDS.map((s) => (
              <button key={s} type="button" aria-pressed={speed === s} onClick={() => setSpeed(s)} className={`px-2.5 py-1 ${speed === s ? "font-medium text-ink" : "text-ink-2 hover:text-ink"}`}>
                {s === 1 ? "Real time" : `${s}×`}
              </button>
            ))}
          </div>
          <button type="button" className={`${secondaryButton} px-3 py-1 text-xs`} onClick={resetClock} disabled={!offset}>
            Now
          </button>
          <button type="button" className={`${secondaryButton} px-3 py-1 text-xs`} onClick={() => view(NEAR_ALT_M)} disabled={!ready}>
            Near Earth
          </button>
          <button type="button" className={`${secondaryButton} px-3 py-1 text-xs`} onClick={() => view(FAR_ALT_M)} disabled={!ready}>
            Out to GEO
          </button>
        </div>}
      </div>

      <div className="mt-3 grid gap-4 xl:grid-cols-[minmax(0,1fr)_25rem]">
        <div className="relative">
          <div
            ref={host}
            className={`relative overflow-hidden rounded-lg bg-black ${GLOBE_HEIGHT}`}
            role="img"
            aria-label={`3-D globe with ${cat ? fmtInt(cat.count) : "the"} ${cat?.full_catalogue ? "tracked objects" : "active satellites"} at their positions for ${clockText(simMs)} UTC`}
            onMouseLeave={() => setHover(null)}
          />
          <div className="pointer-events-none absolute left-3 top-3 rounded-md bg-black/55 px-2.5 py-1.5 text-xs text-white backdrop-blur-sm">
            <div className="tabular font-semibold">{clockText(simMs)} UTC</div>
            <div className="text-white/70">{speed === 1 ? "real time" : `${speed}× speed`}{offset ? ` · ${offset}` : ""}</div>
          </div>
          {(!cat || !drawn) && !loadError && (
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
              <p className="rounded-md bg-black/60 px-3 py-2 text-sm text-white">
                {cat ? "Computing positions with SGP4…" : "Loading today's orbit data (a first full-catalogue download can take a minute)…"}
              </p>
            </div>
          )}
          {hover && (
            <div className="pointer-events-none absolute z-10 rounded-md bg-black/75 px-2 py-1 text-xs text-white" style={{ left: hover.x + 14, top: hover.y + 10 }}>
              <span className="font-semibold">{hover.name}</span> <span className="text-white/70">{hover.regime}</span>
            </div>
          )}
        </div>

        <div className="xl:max-h-[580px] xl:overflow-y-auto xl:pr-1">
          {loadError ? (
            <ErrorBox error={`Could not load the satellites: ${loadError}`} onRetry={() => void loadCatalogue()} />
          ) : selected === null ? (
            <div className="flex h-full flex-col gap-3 text-sm text-ink-2">
              <p className="text-ink">Click any dot, or find a satellite by name.</p>
              {!simple && <p>
                The panel shows its orbit type, altitude, speed, how long one orbit takes, how long it has been up there, who owns it, and the close approaches predicted for it over the next day.
              </p>}
              {!simple && cat && <p className="text-xs">{cat.note}</p>}
            </div>
          ) : details && details.norad_id === selected ? (
            <SatelliteDetails
              sat={details}
              simMs={simMs}
              colour={selColour}
              onClose={() => setSelected(null)}
              onZoom={() => selIdx !== undefined && flyTo(selIdx)}
              onScreenPair={onScreenPair}
            />
          ) : detailsError ? (
            <ErrorBox error={detailsError} />
          ) : (
            <p className="text-sm text-ink-2" aria-live="polite">Loading {selName ?? `NORAD ${selected}`}…</p>
          )}
        </div>
      </div>

      {!simple && cat?.full_catalogue && (
        <div className="mt-3 flex flex-wrap items-center gap-2 text-xs">
          <span className="text-ink-2">Objects (click to show or hide):</span>
          {KINDS.filter((k) => counts[k.key]).map((k) => {
            const off = hidden.includes(k.key);
            return (
              <button
                key={k.key}
                type="button"
                aria-pressed={!off}
                onClick={() => toggleRegime(k.key)}
                title={k.help}
                className={`inline-flex items-center gap-1.5 rounded-full border border-line px-2.5 py-1 ${off ? "text-ink-2 opacity-50" : "text-ink"}`}
              >
                <span
                  className="inline-block h-2 w-2 rounded-full"
                  style={{ background: k.key === "active" ? "linear-gradient(90deg, var(--series-1), var(--series-7))" : `var(${KIND_VAR[k.key]})` }}
                  aria-hidden="true"
                />
                {k.label} <span className="tabular text-ink-2">{fmtInt(counts[k.key])}</span>
              </button>
            );
          })}
        </div>
      )}
      {!simple && <div className="mt-2 flex flex-wrap items-center gap-2 text-xs">
        <span className="text-ink-2">Orbit types (click to show or hide):</span>
        {REGIMES.filter((r) => counts[r]).map((r) => {
          const off = hidden.includes(r);
          return (
            <button
              key={r}
              type="button"
              aria-pressed={!off}
              onClick={() => toggleRegime(r)}
              title={REGIME_HELP[r]}
              className={`inline-flex items-center gap-1.5 rounded-full border border-line px-2.5 py-1 ${off ? "text-ink-2 opacity-50" : "text-ink"}`}
            >
              <span className="inline-block h-2 w-2 rounded-full" style={{ background: REGIME_COLOUR[r] }} aria-hidden="true" />
              {r} <span className="tabular text-ink-2">{fmtInt(counts[r])}</span>
            </button>
          );
        })}
      </div>}
      {feedError && (
        <div className="mt-3">
          <ErrorBox error={`Positions could not be updated: ${feedError}`} />
        </div>
      )}
    </Card>
  );
}
