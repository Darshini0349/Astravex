// Satellite Inspector: API calls, types and small helpers.
import { apiRequest as request, type LiveSatellite } from "../api";

export type Level = "MANOEUVRE" | "REVIEW REQUIRED" | "NO-MANOEUVRE";
export type Kind = "active" | "inactive" | "rocket" | "debris" | "unknown" | null;

export interface SearchItem { norad_id: number; name: string; kind: Kind; regime: string; owner: string | null }
export interface Approach {
  norad_id: number; name: string; kind: Kind; tca_utc: string; miss_distance_km: number; relative_speed_km_s: number;
  miss_rtn_km: [number, number, number] | null; pc: number; ai_risk: number | null; ai_reasons: string[]; recommendation: Level;
}
export interface Risk {
  norad_id: number; hours: number; status: Level; max_pc: number; n_close: number; closest_km: number | null;
  worst: Approach | null; approaches: Approach[]; source: string; computed_utc: string | null; compute_s: number | null; close_km: number;
}
export interface Nearest {
  norad_id: number; time_utc: string; ecef_km: [number, number, number];
  objects: { norad_id: number; name: string; kind: Kind; distance_km: number; relative_speed_km_s: number; ecef_km: [number, number, number] }[];
}
export interface Series {
  norad_id: number; name: string; tca_utc: string | null; miss_distance_km: number | null; recommendation: Level;
  distance_km: (number | null)[]; ecef_km: [number, number, number][];
}
export interface Timeline { norad_id: number; start_utc: string; step_min: number; steps: number; danger_km: number; series: Series[]; primary_ecef_km: [number, number, number][] }
export interface Details extends LiveSatellite { kind: Kind; tle_age_days: number; low_confidence: boolean; years_in_orbit: number | null }
export interface AtRisk { norad_id: number; name: string; pc: number; recommendation: Level; tca_utc: string; miss_distance_km: number; other: string }
export interface WatchItem { norad_id: number; name: string; status: Level; max_pc: number; next_tca_utc: string | null }

const q = (o: Record<string, string | number | undefined | null>) => {
  const p = Object.entries(o).filter(([, v]) => v !== undefined && v !== null && v !== "").map(([k, v]) => `${k}=${encodeURIComponent(String(v))}`);
  return p.length ? `?${p.join("&")}` : "";
};

export const insp = {
  search: (text: string, owner?: string, limit = 12) => request<{ items: SearchItem[] }>(`/satellites/search${q({ q: text, owner, limit })}`),
  details: (id: number) => request<Details>(`/satellites/${id}`),
  risk: (id: number, hours = 48) => request<Risk>(`/satellites/${id}/risk${q({ hours })}`),
  nearest: (id: number, n = 10) => request<Nearest>(`/satellites/${id}/nearest${q({ n })}`),
  timeline: (id: number, extra?: number) => request<Timeline>(`/satellites/${id}/timeline${q({ hours: 48, extra })}`),
  atRisk: (limit = 10) => request<{ items: AtRisk[] }>(`/satellites/at-risk${q({ hours: 48, limit })}`),
  watchlist: () => request<{ items: WatchItem[] }>(`/watchlist`),
  watch: (id: number) => request<{ ok: boolean }>(`/watchlist/${id}`, { method: "POST" }),
  unwatch: (id: number) => request<{ ok: boolean }>(`/watchlist/${id}`, { method: "DELETE" }),
};

// ---------------------------------------------------------------------------------------------- display helpers

export const LEVEL: Record<Level, { label: string; color: string }> = {
  MANOEUVRE: { label: "MANOEUVRE", color: "var(--status-critical)" },
  "REVIEW REQUIRED": { label: "REVIEW", color: "var(--status-warning)" },
  "NO-MANOEUVRE": { label: "SAFE", color: "var(--status-good)" },
};

export const KIND_ICON: Record<string, string> = { active: "🛰", inactive: "🛰", rocket: "🚀", debris: "☄", unknown: "•" };
export const KIND_LABEL: Record<string, string> = { active: "Active satellite", inactive: "Dead satellite", rocket: "Rocket body", debris: "Debris", unknown: "Unknown" };

export const oneIn = (pc: number | null | undefined) => (!pc || pc < 1e-10 ? "< 1 in 10 billion" : pc >= 0.5 ? "1 in 2" : `1 in ${Math.round(1 / pc).toLocaleString()}`);

/** 0..1 position of a Pc on a log bar from 1e-10 to 1e-2. */
export const pcBar = (pc: number) => Math.min(1, Math.max(0, (Math.log10(Math.max(pc, 1e-10)) + 10) / 8));

// SATCAT owner codes -> country flag (two-letter codes) and plain name
const OWNERS: Record<string, [string, string]> = {
  US: ["US", "United States"], PRC: ["CN", "China"], CIS: ["RU", "Russia (CIS)"], IND: ["IN", "India (ISRO)"], JPN: ["JP", "Japan"],
  FR: ["FR", "France"], UK: ["GB", "United Kingdom"], GER: ["DE", "Germany"], IT: ["IT", "Italy"], CA: ["CA", "Canada"],
  ESA: ["EU", "European Space Agency"], EUME: ["EU", "EUMETSAT"], ISS: ["", "International Space Station partners"],
  SKOR: ["KR", "South Korea"], ISRA: ["IL", "Israel"], BRAZ: ["BR", "Brazil"], AUS: ["AU", "Australia"], SPN: ["ES", "Spain"],
  UAE: ["AE", "United Arab Emirates"], NZ: ["NZ", "New Zealand"], ARGN: ["AR", "Argentina"], LUXE: ["LU", "Luxembourg"],
  NETH: ["NL", "Netherlands"], TURK: ["TR", "Turkey"], SAUD: ["SA", "Saudi Arabia"], INDO: ["ID", "Indonesia"], TBD: ["", "Unknown"],
};
export function owner(code: string | null | undefined): string {
  if (!code) return "Unknown";
  const [cc, name] = OWNERS[code] ?? ["", code];
  const flag = cc ? String.fromCodePoint(...[...cc].map((c) => 0x1f1a5 + c.charCodeAt(0))) + " " : "";
  return `${flag}${name}`;
}

// ---------------------------------------------------------------------------------------------- recently viewed (browser storage)

const RECENT_KEY = "astravex.recent";
export function recent(): { norad_id: number; name: string }[] {
  try {
    const v = JSON.parse(localStorage.getItem(RECENT_KEY) || "[]");
    return Array.isArray(v) ? v.slice(0, 5) : [];
  } catch {
    return [];
  }
}
export function pushRecent(norad_id: number, name: string) {
  try {
    const next = [{ norad_id, name }, ...recent().filter((r) => r.norad_id !== norad_id)].slice(0, 5);
    localStorage.setItem(RECENT_KEY, JSON.stringify(next));
  } catch {
    /* storage unavailable: nothing to remember */
  }
}
