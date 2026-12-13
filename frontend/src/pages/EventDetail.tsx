import { useState } from "react";
import { Link, useParams } from "react-router";
import { api, apiKey, ApiError, type EventDetail as Detail, type ReviewDecision } from "../api";
import { ExplanationChart, RiskHistoryChart } from "../components/charts";
import { DataTable } from "../components/DataTable";
import { Card, ErrorBox, Field, inputClass, Loading, Notice, PageHeader, primaryButton, RecommendationBadge, StatTile } from "../components/ui";
import { fmtDate, fmtDays, fmtInt, fmtInterval, fmtLogPc, fmtNum, fmtPct, minusSigns, SCORING_LABELS, SOURCE_LABELS } from "../lib/format";
import { useFetch } from "../lib/useFetch";

const DECISIONS: { value: ReviewDecision; label: string }[] = [
  { value: "MANOEUVRE", label: "Manoeuvre" },
  { value: "NO-MANOEUVRE", label: "No manoeuvre" },
  { value: "MONITOR", label: "Monitor (await the next CDM)" },
];

function ReviewForm({ eventId, onSaved }: { eventId: number; onSaved: () => void }) {
  const [reviewer, setReviewer] = useState(() => localStorage.getItem("sw5-reviewer") ?? "");
  const [decision, setDecision] = useState<ReviewDecision>("MONITOR");
  const [comment, setComment] = useState("");
  const [key, setKey] = useState(apiKey.get());
  const [needKey, setNeedKey] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    apiKey.set(key.trim());
    try {
      await api.review(eventId, { reviewer: reviewer.trim(), decision, comment });
      localStorage.setItem("sw5-reviewer", reviewer.trim());
      setComment("");
      onSaved();
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) setNeedKey(true);
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <form onSubmit={submit} className="flex flex-col gap-3">
      <Field label="Reviewer">
        <input className={inputClass} value={reviewer} onChange={(e) => setReviewer(e.target.value)} required maxLength={80} autoComplete="name" />
      </Field>
      <fieldset className="flex flex-col gap-1.5 text-sm">
        <legend className="mb-1 text-ink-2">Decision</legend>
        {DECISIONS.map((d) => (
          <label key={d.value} className="flex items-center gap-2">
            <input type="radio" name="decision" value={d.value} checked={decision === d.value} onChange={() => setDecision(d.value)} />
            {d.label}
          </label>
        ))}
      </fieldset>
      <Field label="Comment (optional)">
        <textarea className={inputClass} rows={3} value={comment} onChange={(e) => setComment(e.target.value)} maxLength={2000} />
      </Field>
      {(needKey || key) && (
        <Field label="API key" hint="Required when the server sets SW5_API_KEY; kept for this browser session only.">
          <input className={inputClass} type="password" value={key} onChange={(e) => setKey(e.target.value)} autoComplete="off" />
        </Field>
      )}
      {error && <ErrorBox error={error} />}
      <button type="submit" className={primaryButton} disabled={busy || !reviewer.trim()}>
        {busy ? "Saving…" : "Record decision"}
      </button>
    </form>
  );
}

function Summary({ d }: { d: Detail }) {
  const p = d.prediction;
  const ev = d.event;
  return (
    <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
      <StatTile
        label="P(high risk)"
        value={fmtPct(p?.p_high_risk)}
        detail={p ? `alarm ${p.high_risk_alarm ? "raised" : "not raised"} (threshold ${fmtPct(p.decision_threshold, 1)})` : undefined}
      />
      <StatTile label="Forecast final log10 Pc" value={fmtNum(p?.predicted_log10_pc)} detail={p ? `90% interval ${fmtInterval(p.interval_low, p.interval_high)}` : undefined} />
      <StatTile label="Latest input log10 Pc" value={fmtLogPc(ev.latest_input_log10_pc)} detail={ev.latest_input_time_to_tca !== null ? `issued ${fmtDays(ev.latest_input_time_to_tca)} before TCA` : "no input CDM"} />
      <StatTile
        label="Actual final log10 Pc"
        value={fmtLogPc(ev.final_log10_pc)}
        detail={ev.high_risk === null ? (ev.source === "user" ? "outcome unknown" : "label not valid (final CDM > 1 day before TCA)") : ev.high_risk ? "high risk" : "not high risk"}
      />
    </div>
  );
}

export default function EventDetail() {
  const id = Number(useParams().id);
  const { data: d, error, loading, reload } = useFetch(() => api.event(id), `event-${id}`);
  if (error && !d) return <ErrorBox error={error} onRetry={reload} />;
  if (!d) return <Loading />;
  const ev = d.event;
  const p = d.prediction;

  return (
    <div className={loading ? "opacity-60 transition-opacity" : "transition-opacity"}>
      <p className="mb-2 text-sm"><Link to="/events" className="text-ink-2 hover:text-ink">← Events</Link></p>
      <PageHeader
        title={ev.label ? `${ev.label}` : `Event ${ev.event_key}`}
        subtitle={[
          SOURCE_LABELS[ev.source] ?? ev.source,
          ev.mission_id !== null ? `mission ${ev.mission_id}` : null,
          ev.chaser_object_type ? `chaser: ${ev.chaser_object_type.toLowerCase()}` : null,
          d.tca_estimate ? `TCA ≈ ${fmtDate(d.tca_estimate, false)} (inferred)` : null,
          `${ev.n_cdms} CDMs, ${ev.n_input_cdms} before the cutoff`,
        ].filter(Boolean).join(" · ")}
        actions={<RecommendationBadge rec={p?.recommendation} large />}
      />

      {p ? (
        <div className="mb-6 flex flex-col gap-3">
          <Notice title={`Why “${p.recommendation.toLowerCase()}”`}>
            {minusSigns(p.recommendation_reason)}.{" "}
            {p.ood && p.ood_reasons.length > 0 && <>Out-of-distribution input: {minusSigns(p.ood_reasons.join("; "))}. </>}
            <span className="text-xs">{SCORING_LABELS[p.scoring_mode] ?? p.scoring_mode} (model {p.model_version}).</span>
          </Notice>
        </div>
      ) : (
        <div className="mb-6">
          <Notice tone="warning" title="Not scored">No CDM was issued at least {d.cutoff_days} days before TCA, so the model has nothing to forecast from.</Notice>
        </div>
      )}

      <Summary d={d} />

      <div className="mt-6 grid gap-6 xl:grid-cols-5">
        <div className="xl:col-span-3">
          <RiskHistoryChart
            cdms={d.cdms}
            cutoff={d.cutoff_days}
            threshold={d.high_risk_threshold}
            forecast={p ? { point: p.predicted_log10_pc, low: p.interval_low, high: p.interval_high } : null}
          />
        </div>
        <div className="xl:col-span-2">
          {d.explanation ? (
            <ExplanationChart contributions={d.explanation.contributions} baseValue={d.explanation.base_value} />
          ) : (
            <Card><p className="text-sm text-ink-2">No explanation stored for this event.</p></Card>
          )}
        </div>
      </div>

      <div className="mt-6 grid gap-6 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <h2 className="mb-3 text-base font-semibold">CDM history</h2>
          <div className="max-h-96 overflow-auto">
            <DataTable
              rows={d.cdms}
              rowKey={(c) => c.seq}
              caption="CDMs of this event"
              columns={[
                { key: "seq", header: "#", numeric: true, cell: (c) => c.seq + 1 },
                { key: "t", header: "Days to TCA", numeric: true, cell: (c) => fmtNum(c.time_to_tca, 3) },
                { key: "pc", header: "log10 Pc", numeric: true, cell: (c) => fmtLogPc(c.log10_pc) },
                { key: "miss", header: "Miss distance [m]", numeric: true, cell: (c) => fmtInt(c.miss_distance_m) },
                { key: "v", header: "Rel. speed [m/s]", numeric: true, cell: (c) => fmtInt(c.relative_speed_m_s) },
                { key: "mah", header: "Mahalanobis", numeric: true, cell: (c) => fmtNum(c.mahalanobis_distance, 2) },
                { key: "role", header: "Role", cell: (c) => <span className="text-xs text-ink-2">{c.is_final ? "final" : c.is_input ? "input" : "after cutoff"}</span> },
              ]}
            />
          </div>
        </Card>
        <div className="flex flex-col gap-6">
          <Card>
            <h2 className="mb-2 text-base font-semibold">Orbit view</h2>
            <p className="text-sm text-ink-2">{d.orbit.reason}</p>
            <p className="mt-3 text-sm"><Link to="/orbit" className="font-medium underline">Open the Orbit lab</Link></p>
          </Card>
          <Card>
            <h2 className="mb-3 text-base font-semibold">Operator decision</h2>
            {d.reviews.length > 0 && (
              <ul className="mb-4 flex flex-col gap-2 text-sm">
                {d.reviews.map((r) => (
                  <li key={r.id} className="soft-surface px-3 py-2">
                    <div className="font-medium">{DECISIONS.find((x) => x.value === r.decision)?.label ?? r.decision}</div>
                    <div className="text-xs text-ink-2">{r.reviewer} · {fmtDate(r.created_at)}</div>
                    {r.comment && <p className="mt-1 whitespace-pre-wrap">{r.comment}</p>}
                  </li>
                ))}
              </ul>
            )}
            <ReviewForm eventId={ev.id} onSaved={reload} />
          </Card>
        </div>
      </div>
    </div>
  );
}
