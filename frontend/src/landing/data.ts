// Landing-page data: real positions from our API (this project's SGP4 engine), with a cached snapshot as fallback.
import { api, type LiveConjunction } from "../api";

export const EARTH_KM = 6371;
export type Kind = 0 | 1 | 2 | 3 | 4; // active, inactive, rocket, debris, unknown

export interface Sky {
  count: number;
  ids: Int32Array;
  kinds: Uint8Array;
  p0: Float32Array; // ECEF km at t0
  p1: Float32Array; // ECEF km one step later
  stepS: number;
  fetched: string;
  live: boolean;
}

export interface PolicyRow { split: string; pool: string; policy: string; n_high_risk: number; high_risk_in_review: number; high_risk_in_manoeuvre: number; review_rate: number; false_manoeuvres: number }
export interface Story {
  total48: number;
  manoeuvre48: number;
  pair: LiveConjunction;
  pairPc: number;
  hours: number;
  caught: number;
  dangerous: number;
  esaCaught: number;
  reviewRate: number;
  falseManoeuvres: number;
  live: boolean;
}

const KIND_CODE: Record<string, Kind> = { active: 0, inactive: 1, rocket: 2, debris: 3, unknown: 4, a: 0, i: 1, r: 2, d: 3, u: 4 };

async function liveSky(): Promise<Sky> {
  const start = new Date(Math.floor(Date.now() / 60_000) * 60_000).toISOString();
  const [cat, w] = await Promise.all([api.liveSatellites(), api.livePositions(start, 60, 2)]);
  if (w.count !== cat.count || w.catalog !== cat.catalog) throw new Error("catalogue changed");
  const n = cat.count;
  return {
    count: n, ids: Int32Array.from(cat.norad_ids), kinds: Uint8Array.from(cat.kinds, (k) => KIND_CODE[k] ?? 4),
    p0: w.data.slice(0, n * 3), p1: w.data.slice(n * 3, n * 6), stepS: w.stepMs / 1000, fetched: cat.fetched_utc, live: true,
  };
}

async function snapshotSky(): Promise<Sky> {
  const [meta, buf] = await Promise.all([
    fetch("/data/sky-meta.json").then((r) => r.json()),
    fetch("/data/sky-pos.bin").then((r) => r.arrayBuffer()),
  ]);
  const n = meta.count as number;
  const d = new Float32Array(buf);
  return {
    count: n, ids: Int32Array.from(meta.norad_ids as number[]), kinds: Uint8Array.from((meta.kinds as string).split(""), (k) => KIND_CODE[k] ?? 4),
    p0: d.slice(0, n * 3), p1: d.slice(n * 3, n * 6), stepS: meta.step_s, fetched: meta.fetched_utc, live: false,
  };
}

export const loadSky = () => liveSky().catch(() => snapshotSky());

function fromPolicy(rows: PolicyRow[]) {
  const s2 = rows.filter((r) => r.split === "S2");
  const dep = s2.find((r) => r.policy.startsWith("deployed"));
  const lrp = s2.find((r) => r.policy.startsWith("LRP"));
  if (!dep || !lrp) throw new Error("policy rows missing");
  return { caught: dep.high_risk_in_review, dangerous: dep.n_high_risk, esaCaught: lrp.high_risk_in_manoeuvre, reviewRate: dep.review_rate, falseManoeuvres: dep.false_manoeuvres };
}

export async function loadStory(): Promise<Story> {
  const snap = () => fetch("/data/story.json").then((r) => r.json());
  try {
    const [rep, rpt] = await Promise.all([api.liveReport(3, 48), api.reports()]);
    const man = rep.buckets.find((b) => b.recommendation === "MANOEUVRE");
    if (!man?.items.length) throw new Error("no manoeuvre pair");
    const policy = (rpt.phases as unknown as { phase5?: { policy?: PolicyRow[] } }).phase5?.policy ?? [];
    return { total48: rep.total, manoeuvre48: man.count, pair: man.items[0], pairPc: man.pc_estimates[0], hours: rep.hours, ...fromPolicy(policy), live: true };
  } catch {
    const s = await snap();
    return { total48: s.total_48h, manoeuvre48: s.manoeuvre_48h, pair: s.pair, pairPc: s.pair_pc, hours: 48, ...fromPolicy(s.policy_s2), live: false };
  }
}

/** Same estimate as the API: Pc from the miss distance with the assumed covariance, the σ scaled by `k`. */
export function pcFor(missKm: number, k = 1): number {
  const s2 = Math.SQRT2 * 0.1 * Math.SQRT2 * Math.sqrt(0.5 * (0.3 ** 2 + 0.1 ** 2)) * k * k;
  return (0.01 ** 2 / (2 * s2)) * Math.exp(-(missKm ** 2) / (2 * s2));
}
