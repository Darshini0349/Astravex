// Mission control: shared state (simulation clock, filters, selection) and the sky data from our API.
import { useEffect, useState } from "react";
import { api } from "../api";

export const EARTH_KM = 6371;
export const KINDS = ["active", "inactive", "rocket", "debris", "unknown"] as const;
export type KindName = (typeof KINDS)[number];
export const LAYERS = ["LEO", "MEO", "GEO"] as const;
export type LayerName = (typeof LAYERS)[number];

export interface Catalogue {
  count: number; ids: Int32Array; names: string[]; kinds: Uint8Array; layers: Uint8Array; index: Map<number, number>;
  catalog: string; fetched: string; activeCount: number; debrisCount: number;
}
export interface Anchor { t0: number; stepS: number; p0: Float32Array; p1: Float32Array }

const KIND_CODE: Record<string, number> = { active: 0, inactive: 1, rocket: 2, debris: 3, unknown: 4 };
// HEO objects spend most time between LEO and GEO: they are shown with the MEO layer
const LAYER_CODE: Record<string, number> = { LEO: 0, MEO: 1, HEO: 1, GEO: 2 };

let catP: Promise<Catalogue> | null = null;
export function catalogue(): Promise<Catalogue> {
  catP ??= api.liveSatellites().then((c) => {
    const kinds = Uint8Array.from(c.kinds, (k) => KIND_CODE[k] ?? 4);
    return {
      count: c.count, ids: Int32Array.from(c.norad_ids), names: c.names, kinds,
      layers: Uint8Array.from(c.regimes, (r) => LAYER_CODE[r] ?? 1),
      index: new Map(c.norad_ids.map((id, i) => [id, i])), catalog: c.catalog, fetched: c.fetched_utc,
      activeCount: kinds.reduce((n, k) => n + (k === 0 ? 1 : 0), 0), debrisCount: kinds.reduce((n, k) => n + (k === 3 ? 1 : 0), 0),
    };
  });
  catP.catch(() => (catP = null));
  return catP;
}

/** Real SGP4 positions at time t (rounded to the minute) and one minute later, from /orbital/live/positions. */
export async function anchorAt(t: number): Promise<Anchor> {
  const t0 = Math.floor(t / 60_000) * 60_000;
  const w = await api.livePositions(new Date(t0).toISOString(), 60, 2);
  const n = w.count;
  return { t0, stepS: 60, p0: w.data.slice(0, n * 3), p1: w.data.slice(n * 3, n * 6) };
}

// ------------------------------------------------------------------------------------------------ mutable state

type Listener = () => void;
export const mc = {
  // simulation clock: sim time = anchorSim + (wall - anchorWall) * speed while playing
  anchorSim: Date.now(), anchorWall: performance.now(), playing: true, speed: 1,
  layers: [true, true, true] as boolean[],
  kinds: [true, true, true, true, true, true] as boolean[], // active, dead, rocket, debris, unknown, high risk
  selected: null as number | null, // NORAD ID
  follow: false,
  risky: new Set<number>(), // NORAD IDs in a Manoeuvre approach in the next 48 h
  lowQuality: false,
  resetView: 0,
  fps: 0,
};
const listeners = new Set<Listener>();
export const emit = () => listeners.forEach((l) => l());
export function useMc<T>(pick: () => T): T {
  const [, force] = useState(0);
  useEffect(() => {
    const l = () => force((n) => n + 1);
    listeners.add(l);
    return () => void listeners.delete(l);
  }, []);
  return pick();
}

export const HORIZON_MS = 48 * 3600_000;
export function simNow(): number {
  return mc.playing ? mc.anchorSim + (performance.now() - mc.anchorWall) * mc.speed : mc.anchorSim;
}
export function setSim(t: number, playing = mc.playing) {
  const now = Date.now();
  mc.anchorSim = Math.min(Math.max(t, now), now + HORIZON_MS);
  mc.anchorWall = performance.now();
  mc.playing = playing;
  emit();
}
export function setSpeed(s: number) {
  mc.anchorSim = simNow();
  mc.anchorWall = performance.now();
  mc.speed = s;
  emit();
}

/** Sub-solar direction in Earth-fixed coordinates (x toward 0°E, z north) at time t. */
export function sunEcef(t: number): [number, number, number] {
  const d = new Date(t);
  const doy = (Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate()) - Date.UTC(d.getUTCFullYear(), 0, 0)) / 86_400_000;
  const decl = ((23.44 * Math.PI) / 180) * Math.sin((2 * Math.PI * (doy - 81)) / 365);
  const lon = (-((d.getUTCHours() + d.getUTCMinutes() / 60 + d.getUTCSeconds() / 3600) - 12) * 15 * Math.PI) / 180;
  return [Math.cos(decl) * Math.cos(lon), Math.cos(decl) * Math.sin(lon), Math.sin(decl)];
}
