// Small shared pieces for live data: time-window picker, "last updated", low-confidence badge and AI-risk chip.
import { fmtDate } from "../lib/format";

export const WINDOWS = [
  { h: 24, label: "Next 24 h" },
  { h: 48, label: "48 h" },
  { h: 168, label: "7 days" },
] as const;

export function WindowPicker({ value, onChange }: { value: number; onChange: (h: number) => void }) {
  return (
    <div className="segmented flex text-xs" role="group" aria-label="Time window">
      {WINDOWS.map((w) => (
        <button key={w.h} type="button" aria-pressed={value === w.h} onClick={() => onChange(w.h)}
          className={`px-2.5 py-1 ${value === w.h ? "font-medium text-ink" : "text-ink-2 hover:text-ink"}`}>
          {w.label}
        </button>
      ))}
    </div>
  );
}

export function Updated({ what, iso }: { what: string; iso: string | null | undefined }) {
  if (!iso) return null;
  return <span className="text-xs text-ink-2">Last updated ({what}): {fmtDate(iso)}</span>;
}

export function LowConfidence({ ages }: { ages: (number | null | undefined)[] }) {
  const known = ages.filter((a): a is number => typeof a === "number");
  const missing = ages.length - known.length;
  const oldest = known.length ? Math.max(...known) : null;
  const tip =
    (missing ? "An object has no current elements in the live catalogue. " : "") +
    (oldest !== null ? `Oldest orbit elements: ${oldest.toFixed(1)} days. ` : "") +
    "Elements older than 7 days give SGP4 position errors of 10 km or more, so this prediction is low confidence.";
  return (
    <span className="badge-low inline-flex cursor-help items-center rounded-full px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide" title={tip}>
      Low confidence
    </span>
  );
}

export function AiRisk({ p, reasons }: { p: number | null | undefined; reasons?: string[] }) {
  if (p === null || p === undefined) return null;
  const pct = p >= 0.995 ? ">99%" : p < 0.005 ? "<1%" : `${Math.round(p * 100)}%`;
  const tone = p >= 0.3 ? "var(--status-critical)" : p >= 0.097 ? "var(--status-warning)" : "var(--status-good)";
  return (
    <span className="inline-flex cursor-help items-center gap-1 text-xs" title={`AI risk: the bridge model's probability that an approach like this ends up high risk (Pc ≥ 1e-6), learned from ESA history. Why: ${(reasons ?? []).join("; ")}`}>
      <span className="inline-block size-2 rounded-full" style={{ background: tone }} />
      <span className="tabular font-semibold">AI {pct}</span>
    </span>
  );
}

export function AiReasons({ reasons }: { reasons?: string[] }) {
  if (!reasons?.length) return null;
  return <span className="text-[11px] text-ink-2">Why: {reasons.join(" + ")}</span>;
}

export const LIVE_LIMITS =
  "Live Pc uses an assumed covariance (σ 100 / 300 / 100 m per object, 10 m hard-body radius) because public TLEs carry none. " +
  "AI risk comes from a bridge model trained on ESA history with only these live features; it did not beat the physics rule on F2 (see Models).";
