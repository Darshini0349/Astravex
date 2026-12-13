// Shared live data for the demo pages: one cached 48 h report (bell, Live page and Alerts page share it).
import { useEffect, useState } from "react";
import { api, type LiveConjunction, type LiveReport } from "../api";

const TTL_MS = 60_000;
let cached: { at: number; p: Promise<LiveReport> } | null = null;

export function report48(): Promise<LiveReport> {
  if (!cached || Date.now() - cached.at > TTL_MS) {
    const p = api.liveReport(500, 48);
    cached = { at: Date.now(), p };
    p.catch(() => (cached = null));
  }
  return cached.p;
}

export function useReport48(pollMs = 0) {
  const [data, setData] = useState<LiveReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let alive = true;
    const load = () => report48().then((d) => alive && (setData(d), setError(null))).catch((e) => alive && setError(e instanceof Error ? e.message : String(e)));
    load();
    const t = pollMs ? window.setInterval(load, pollMs) : 0;
    return () => {
      alive = false;
      window.clearInterval(t);
    };
  }, [pollMs]);
  return { data, error };
}

export function useNow(ms = 1000): number {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const t = window.setInterval(() => setNow(Date.now()), ms);
    return () => window.clearInterval(t);
  }, [ms]);
  return now;
}

export function countdown(ms: number): string {
  if (ms <= 0) return "passed";
  const h = Math.floor(ms / 3_600_000), m = Math.floor((ms % 3_600_000) / 60_000), s = Math.floor((ms % 60_000) / 1000);
  return `in ${h} h ${String(m).padStart(2, "0")} m ${String(s).padStart(2, "0")} s`;
}

export const metres = (km: number) => (km < 1 ? `${Math.round(km * 1000).toLocaleString()} m` : `${km.toFixed(2)} km`);
export const timeUtc = (iso: string) => new Date(iso).toISOString().slice(5, 16).replace("T", " ") + " UTC";

const PLAIN: [RegExp, (m: RegExpMatchArray) => string][] = [
  [/^high physics Pc/, () => "High collision probability"],
  [/^physics Pc/, () => "Collision probability"],
  [/^very close pass \((.+)\)/, (m) => `Very close pass (${m[1]})`],
  [/^miss distance \((.+)\)/, (m) => `Miss distance ${m[1]}`],
  [/^fast encounter \((.+)\)/, (m) => `Fast crossing (${m[1]})`],
  [/^soon/, () => "Happens soon"],
  [/^busy altitude \((.+)\)|^other object's altitude \((.+)\)/, (m) => `Crowded altitude (${m[1] ?? m[2]})`],
  [/^crossing orbit tilt \((.+)\)/, (m) => `Other object's orbit tilt (${m[1]})`],
  [/^orbit tilt \((.+)\)/, (m) => `Orbit tilt (${m[1]})`],
  [/^other orbit shape/, () => "Other object's orbit shape"],
  [/^orbit shape/, () => "Orbit shape"],
  [/^uncertain orbit \(elements (.+) old\)/, (m) => `Uncertain orbit (data ${m[1]} old)`],
  [/^far apart/, () => "Far apart, low probability"],
];

/** At most 3 short plain-English reasons; drops the training-window note. */
export function plainReasons(reasons: string[] | undefined): string[] {
  const out: string[] = [];
  for (const r of reasons ?? []) {
    if (r.startsWith("under 2 days")) continue;
    const hit = PLAIN.find(([re]) => re.test(r));
    const text = hit ? hit[1](r.match(hit[0])!) : r.charAt(0).toUpperCase() + r.slice(1);
    if (!out.includes(text)) out.push(text);
    if (out.length === 3) break;
  }
  return out;
}

export const COVARIANCE_TIP =
  "Collision probability (Pc) is estimated from the miss distance with an assumed position uncertainty of 100 / 300 / 100 m (radial / along-track / cross-track) per object and a 10 m combined size, because public orbit data carries no uncertainty.";

// ---------------------------------------------------------------------------------------------- collision reports

const IST = new Intl.DateTimeFormat("en-IN", { timeZone: "Asia/Kolkata", day: "2-digit", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit", hour12: false });
/** "12 Dec 2026, 19:48 IST" */
export const ist = (t: string | number) => `${IST.format(new Date(t)).replace(/,? (\d\d:\d\d)$/, ", $1")} IST`;
export const utcFull = (t: string | number) => `${new Date(t).toISOString().slice(0, 16).replace("T", " ")} UTC`;
export const pairId = (c: LiveConjunction) => `${c.norad_id_1}-${c.norad_id_2}-${Math.round(Date.parse(c.tca_utc) / 1000)}`;
export const reportUrl = (c: LiveConjunction) => `/reports/${pairId(c)}`;
