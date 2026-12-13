import { useState, type ReactNode } from "react";
import type { Recommendation } from "../api";

export function Card({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <section className={`panel p-5 sm:p-6 ${className}`}>{children}</section>;
}

export function PageHeader({ title, subtitle, actions }: { title: string; subtitle?: ReactNode; actions?: ReactNode }) {
  return (
    <div className="relative mb-8 flex flex-wrap items-end justify-between gap-4">
      <div className="relative">
        <div className="accent-rule mb-4" aria-hidden="true" />
        <h1 className="title-gradient text-3xl font-semibold tracking-tight sm:text-4xl">{title}</h1>
        {subtitle && <p className="mt-2 max-w-3xl text-sm leading-relaxed text-ink-2 sm:text-[0.95rem]">{subtitle}</p>}
      </div>
      {actions}
    </div>
  );
}

/** A figure with a title, an optional legend and the table-view twin every chart carries. */
export function ChartCard({
  title,
  subtitle,
  legend,
  chart,
  table,
  className = "",
}: {
  title: string;
  subtitle?: ReactNode;
  legend?: ReactNode;
  chart: ReactNode;
  table?: ReactNode;
  className?: string;
}) {
  const [view, setView] = useState<"chart" | "table">("chart");
  return (
    <figure className={`panel p-5 sm:p-6 ${className}`}>
      <figcaption className="mb-3 flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold">{title}</h2>
          {subtitle && <p className="mt-0.5 text-sm text-ink-2">{subtitle}</p>}
        </div>
        {table && (
          <div className="segmented flex text-xs" role="group" aria-label={`${title}: view`}>
            {(["chart", "table"] as const).map((v) => (
              <button
                key={v}
                type="button"
                aria-pressed={view === v}
                onClick={() => setView(v)}
                className={`px-3 py-1 capitalize ${view === v ? "font-medium text-ink" : "text-ink-2 hover:text-ink"}`}
              >
                {v}
              </button>
            ))}
          </div>
        )}
      </figcaption>
      {view === "chart" ? (
        <>
          {legend && <div className="mb-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-ink-2">{legend}</div>}
          {chart}
        </>
      ) : (
        <div className="max-h-[420px] overflow-auto">{table}</div>
      )}
    </figure>
  );
}

export function LegendKey({ color, label, shape = "rect" }: { color: string; label: string; shape?: "rect" | "line" | "dash" | "dot" | "ring" }) {
  const mark =
    shape === "dash" ? (
      <span className="inline-block w-4 border-t-2 border-dashed" style={{ borderColor: color }} />
    ) : shape === "line" ? (
      <span className="inline-block h-0.5 w-4 rounded" style={{ background: color }} />
    ) : shape === "dot" ? (
      <span className="inline-block size-2.5 rounded-full" style={{ background: color }} />
    ) : shape === "ring" ? (
      <span className="inline-block size-2.5 rounded-full border-2" style={{ borderColor: color }} />
    ) : (
      <span className="inline-block size-2.5 rounded-sm" style={{ background: color }} />
    );
  return (
    <span className="inline-flex items-center gap-1.5">
      {mark}
      {label}
    </span>
  );
}

export function StatTile({ label, value, detail, tip }: { label: string; value: ReactNode; detail?: ReactNode; tip?: string }) {
  return (
    <div className="panel tile px-5 py-4" title={tip}>
      <div className="text-xs font-medium uppercase tracking-[0.08em] text-ink-2">
        {label}
        {tip && <span className="ml-1 cursor-help normal-case" aria-label={tip}>ⓘ</span>}
      </div>
      <div className="tabular mt-2 text-2xl font-semibold tracking-tight sm:text-[1.7rem]">{value}</div>
      {detail && <div className="mt-0.5 text-xs text-ink-2">{detail}</div>}
    </div>
  );
}

// ------------------------------------------------------------------------------------------------ status

export const STATUS: Record<Recommendation, { color: string; tone: string; label: string; rule: string }> = {
  MANOEUVRE: {
    color: "var(--status-critical)", tone: "critical", label: "Manoeuvre",
    rule: "Manoeuvre: the whole 90% interval of the forecast final risk is at or above log10 Pc = −6 (1 in a million). Live approaches: physics Pc ≥ 1e-4.",
  },
  "REVIEW REQUIRED": {
    color: "var(--status-warning)", tone: "warning", label: "Review required",
    rule: "Review required: the 90% interval straddles −6, or the classifier alarm fires (P(high risk) ≥ 12.5%), or the event is out of distribution. Cautious by design: close calls go to a human. Live approaches: physics Pc 1e-6 to 1e-4.",
  },
  "NO-MANOEUVRE": {
    color: "var(--status-good)", tone: "good", label: "No manoeuvre",
    rule: "No manoeuvre: the whole 90% interval is below −6, the classifier alarm is quiet (P < 12.5%) and the event is in distribution. Live approaches: physics Pc below 1e-6.",
  },
};

export function StatusIcon({ rec, size = 16 }: { rec: Recommendation; size?: number }) {
  const color = STATUS[rec].color;
  if (rec === "NO-MANOEUVRE")
    return (
      <svg width={size} height={size} viewBox="0 0 16 16" aria-hidden="true">
        <circle cx="8" cy="8" r="7" fill={color} />
        <path d="M4.6 8.2l2.2 2.2 4.6-4.8" fill="none" stroke="#fff" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    );
  if (rec === "REVIEW REQUIRED")
    return (
      <svg width={size} height={size} viewBox="0 0 16 16" aria-hidden="true">
        <path d="M8 1.2l7 12.6H1z" fill={color} />
        <path d="M8 5.6v4" stroke="#0b0b0b" strokeWidth="1.8" strokeLinecap="round" />
        <circle cx="8" cy="11.9" r="1" fill="#0b0b0b" />
      </svg>
    );
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" aria-hidden="true">
      <path d="M5.1 1h5.8L15 5.1v5.8L10.9 15H5.1L1 10.9V5.1z" fill={color} />
      <path d="M8 4.4v4.4" stroke="#fff" strokeWidth="1.8" strokeLinecap="round" />
      <circle cx="8" cy="11.4" r="1" fill="#fff" />
    </svg>
  );
}

/** Recommendation: status icon + text label, never colour alone. */
export function RecommendationBadge({ rec, large = false }: { rec: Recommendation | null | undefined; large?: boolean }) {
  if (!rec) return <span className="text-sm text-ink-2">Not scored</span>;
  return (
    <span
      title={STATUS[rec].rule}
      className={`inline-flex cursor-help items-center gap-1.5 rounded-full border border-line bg-surface-2/70 font-medium backdrop-blur ${large ? "px-3 py-1.5 text-base" : "px-2 py-0.5 text-xs"}`}
    >
      <StatusIcon rec={rec} size={large ? 18 : 13} />
      {STATUS[rec].label}
    </span>
  );
}

// ------------------------------------------------------------------------------------------------ misc

export function Notice({ tone = "info", title, children }: { tone?: "info" | "warning" | "error"; title?: string; children: ReactNode }) {
  const bar = tone === "error" ? "var(--status-critical)" : tone === "warning" ? "var(--status-warning)" : "var(--series-1)";
  return (
    <div className="soft-surface px-4 py-3 text-sm" style={{ borderLeft: `3px solid ${bar}`, boxShadow: `inset 12px 0 24px -20px ${bar}` }} role={tone === "error" ? "alert" : "note"}>
      {title && <div className="mb-0.5 font-medium">{title}</div>}
      <div className="text-ink-2">{children}</div>
    </div>
  );
}

export function Loading({ label = "Loading…" }: { label?: string }) {
  return (
    <div className="flex flex-col items-center gap-3 py-10" role="status">
      <div className="orbit-loader" aria-hidden="true">
        <span />
      </div>
      <p className="text-center text-sm text-ink-2">{label}</p>
    </div>
  );
}

export function ErrorBox({ error, onRetry }: { error: string; onRetry?: () => void }) {
  return (
    <Notice tone="error" title="Something went wrong">
      <span>{error}</span>
      {onRetry && (
        <button type="button" onClick={onRetry} className="ml-3 font-medium text-ink underline">
          Retry
        </button>
      )}
    </Notice>
  );
}

/** One whole split into parts (tall segmented bar): values print inside a part only when they fit. */
export function SegmentedBar({ parts, ariaLabel }: { parts: { label: string; value: number; color: string; ink: string }[]; ariaLabel: string }) {
  const total = parts.reduce((s, p) => s + p.value, 0);
  if (!total) return <p className="text-sm text-ink-2">No data yet.</p>;
  return (
    <div className="flex h-8 w-full gap-1" role="img" aria-label={ariaLabel}>
      {parts
        .filter((p) => p.value > 0)
        .map((p) => {
          const share = p.value / total;
          return (
            <div
              key={p.label}
              title={`${p.label}: ${p.value.toLocaleString()} (${(100 * share).toFixed(1)}%)`}
              className="flex h-full items-center overflow-hidden rounded-md px-2 text-xs font-medium transition-[filter] hover:brightness-110"
              style={{ width: `${100 * share}%`, background: p.color, color: p.ink }}
            >
              {share >= 0.08 ? `${(100 * share).toFixed(0)}%` : ""}
            </div>
          );
        })}
    </div>
  );
}

export function Field({ label, children, hint }: { label: string; children: ReactNode; hint?: ReactNode }) {
  return (
    <label className="flex flex-col gap-1 text-sm">
      <span className="text-xs font-medium tracking-wide text-ink-2">{label}</span>
      {children}
      {hint && <span className="text-xs text-ink-2">{hint}</span>}
    </label>
  );
}

export const inputClass = "input";
export const buttonClass = "btn";
export const primaryButton = `${buttonClass} btn-primary`;
export const secondaryButton = `${buttonClass} btn-secondary`;
