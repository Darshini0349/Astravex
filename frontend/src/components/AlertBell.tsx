// Alert bell: the exact number of Manoeuvre-level approaches in the next 48 h, the top 5, and a test button.
import { useState } from "react";
import { Link } from "react-router";
import { api } from "../api";
import { countdown, metres, useNow, useReport48, reportUrl } from "../lib/live";

export function AlertBell({ placement = "side" }: { placement?: "side" | "top" }) {
  const { data } = useReport48(120_000);
  const [open, setOpen] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const now = useNow(open ? 1000 : 60_000);
  const man = data?.buckets.find((b) => b.recommendation === "MANOEUVRE");
  const n = man?.count ?? 0;
  const test = () => {
    setMsg("Sending…");
    api.testAlert()
      .then((a) => setMsg(a.telegram_sent ? "Test alert sent to Telegram." : "Test alert stored; Telegram is not configured."))
      .catch((e) => setMsg(e instanceof Error ? e.message : String(e)));
  };
  return (
    <div className="relative">
      <button type="button" className="menu-button relative" aria-label={`${n} Manoeuvre alerts in the next 48 hours`} aria-expanded={open} onClick={() => setOpen((o) => !o)}>
        <svg className="size-[18px]" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M6 8a6 6 0 1 1 12 0c0 7 3 9 3 9H3s3-2 3-9M10.3 21a1.94 1.94 0 0 0 3.4 0" />
        </svg>
        {n > 0 && (
          <span className="tabular absolute -right-2 -top-2 min-w-[1.3rem] rounded-full bg-[var(--status-critical)] px-1 text-center text-[10px] font-bold leading-[1.3rem] text-white">{n}</span>
        )}
      </button>
      {open && (
        <div className={`panel fixed z-50 w-[min(24rem,calc(100vw-1rem))] p-0 ${placement === "side" ? "left-[15.5rem] top-4" : "right-2 top-14"}`} role="dialog" aria-label="Alerts">
          <div className="flex items-center justify-between border-b border-[var(--border)] px-4 py-3">
            <p className="text-sm font-semibold">{n} Manoeuvre alerts · next 48 h</p>
            <button type="button" className="text-xs underline" onClick={() => setOpen(false)}>Close</button>
          </div>
          <ul className="px-4">
            {man?.items.slice(0, 5).map((c) => (
              <li key={`${c.norad_id_1}-${c.norad_id_2}-${c.tca_utc}`} className="border-b border-[var(--border)] py-2.5">
                <p className="truncate text-sm font-medium">{c.name_1} × {c.name_2}</p>
                <p className="tabular text-xs text-ink-2">{countdown(Date.parse(c.tca_utc) - now)} · miss {metres(c.min_range_km)}
                  {" · "}<Link to={reportUrl(c)} onClick={() => setOpen(false)} className="font-medium text-[color:var(--series-1)] hover:underline">View report</Link></p>
              </li>
            ))}
          </ul>
          <div className="flex flex-wrap items-center gap-2 px-4 py-3">
            <Link to="/alerts" onClick={() => setOpen(false)} className="btn btn-primary text-xs">All alerts</Link>
            <button type="button" className="btn btn-secondary text-xs" onClick={test} title="Admin: sends a test alert to Telegram if configured">Send test alert</button>
            {msg && <span className="text-xs text-ink-2">{msg}</span>}
          </div>
        </div>
      )}
    </div>
  );
}
