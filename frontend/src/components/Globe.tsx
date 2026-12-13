// 3-D view of two propagated orbits and their closest approaches (CesiumJS, loaded on demand).
// Imagery is the Natural Earth II texture shipped with Cesium, so no Cesium ion account or token is needed.
import * as Cesium from "cesium";
import "cesium/Build/Cesium/Widgets/widgets.css";
import { useCallback, useEffect, useRef, useState } from "react";
import type { ConjunctionResponse } from "../api";
import { cssVar, useResolvedTheme } from "../lib/theme";
import { Notice, secondaryButton } from "./ui";

const km = (p: number[]) => new Cesium.Cartesian3(p[0] * 1000, p[1] * 1000, p[2] * 1000);

export default function Globe({ data, height = 460 }: { data: ConjunctionResponse; height?: number }) {
  const host = useRef<HTMLDivElement>(null);
  const widgetRef = useRef<Cesium.CesiumWidget | null>(null);
  const [ready, setReady] = useState(false);
  const [failed, setFailed] = useState<string | null>(null);
  const theme = useResolvedTheme();

  // the widget lives as long as the component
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
      setFailed(e instanceof Error ? e.message : String(e));
      return;
    }
    widgetRef.current = widget;
    setReady(true);
    return () => {
      widgetRef.current = null;
      setReady(false);
      if (!widget.isDestroyed()) widget.destroy();
    };
  }, []);

  // tracks and approach markers, rebuilt when the result or the colour theme changes
  useEffect(() => {
    const widget = widgetRef.current;
    if (!ready || !widget) return;
    const scene = widget.scene;
    const lines = new Cesium.PolylineCollection();
    const points = new Cesium.PointPrimitiveCollection();
    const labels = new Cesium.LabelCollection();
    const colours = [cssVar("--series-1"), cssVar("--series-2")].map((c) => Cesium.Color.fromCssColorString(c));
    const all: Cesium.Cartesian3[] = [];
    data.tracks.objects.forEach((track, i) => {
      const positions = track.ecef_km.map(km);
      all.push(...positions);
      lines.add({ positions, width: 2, material: Cesium.Material.fromType("Color", { color: colours[i % 2] }) });
      if (positions.length) {
        points.add({ position: positions[0], pixelSize: 8, color: colours[i % 2], outlineColor: Cesium.Color.WHITE, outlineWidth: 2 });
      }
    });
    data.approaches.forEach((a, i) => {
      const mid = Cesium.Cartesian3.midpoint(km(a.ecef_a_km), km(a.ecef_b_km), new Cesium.Cartesian3());
      points.add({
        position: mid, pixelSize: i === 0 ? 12 : 9, color: Cesium.Color.WHITE, outlineColor: Cesium.Color.BLACK, outlineWidth: 2,
        disableDepthTestDistance: Number.POSITIVE_INFINITY,
      });
      labels.add({
        position: mid, text: `TCA ${i + 1}`, font: "12px system-ui, sans-serif",
        fillColor: Cesium.Color.WHITE, outlineColor: Cesium.Color.BLACK, outlineWidth: 3, style: Cesium.LabelStyle.FILL_AND_OUTLINE,
        pixelOffset: new Cesium.Cartesian2(10, -10), disableDepthTestDistance: Number.POSITIVE_INFINITY,
      });
    });
    scene.primitives.add(lines);
    scene.primitives.add(points);
    scene.primitives.add(labels);
    if (all.length) widget.camera.flyToBoundingSphere(Cesium.BoundingSphere.fromPoints(all), { duration: 0 });
    scene.requestRender();
    return () => {
      if (widget.isDestroyed()) return;
      scene.primitives.remove(lines);
      scene.primitives.remove(points);
      scene.primitives.remove(labels);
      scene.requestRender();
    };
  }, [data, theme, ready]);

  const fitOrbits = useCallback(() => {
    const widget = widgetRef.current;
    const all = data.tracks.objects.flatMap((t) => t.ecef_km.map(km));
    if (widget && all.length) widget.camera.flyToBoundingSphere(Cesium.BoundingSphere.fromPoints(all), { duration: 1 });
  }, [data]);

  const focusApproach = useCallback(() => {
    const widget = widgetRef.current;
    const a = data.approaches[0];
    if (!widget || !a) return;
    const mid = Cesium.Cartesian3.midpoint(km(a.ecef_a_km), km(a.ecef_b_km), new Cesium.Cartesian3());
    widget.camera.flyToBoundingSphere(new Cesium.BoundingSphere(mid, 150_000), { duration: 1.2 });
  }, [data]);

  if (failed)
    return (
      <Notice tone="warning" title="3-D view unavailable">
        The globe needs WebGL, which this browser could not start ({failed}). The approaches table and the separation chart show the same results.
      </Notice>
    );
  return (
    <div>
      <div ref={host} className="relative overflow-hidden rounded-lg bg-black" style={{ height }} role="img" aria-label="3-D view of both orbits in the Earth-fixed frame, with the closest approaches marked" />
      <div className="mt-2 flex flex-wrap gap-2">
        <button type="button" className={secondaryButton} onClick={fitOrbits} disabled={!ready}>
          Show both orbits
        </button>
        <button type="button" className={secondaryButton} onClick={focusApproach} disabled={!ready || !data.approaches.length}>
          Zoom to the closest approach
        </button>
      </div>
    </div>
  );
}
