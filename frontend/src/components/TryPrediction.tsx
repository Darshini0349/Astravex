// "Try a prediction" panel on the Overview: runs the deployed model live on one real ESA event and shows its forecast
// next to what actually happened. Nothing is saved (save: false), so no API key is needed.
import { useState, type FormEvent } from "react";
import { Link } from "react-router";
import { api, type CDMRecord, type EventSummary, type PredictResponse } from "../api";
import { fmtInterval, fmtLogPc, fmtNum, fmtPct, minusSigns } from "../lib/format";
import { ErrorBox, Field, inputClass, primaryButton, RecommendationBadge, secondaryButton, StatTile, STATUS } from "./ui";

type Busy = "id" | "high" | "low" | null;
type Run = { key: string; res: PredictResponse; ev: EventSummary | null; cdms: CDMRecord[]; note: string };

// Same rule as ml/data_processing/events.py with configs/data.yaml `problem`: the outcome is the final CDM's log10 Pc,
// valid only when that CDM was issued less than 1 day before TCA; high risk means log10 Pc >= -6.
const FINAL_WINDOW_DAYS = 1;
const HIGH_RISK_LOG10 = -6;

const esaNumber = (key: string) => Number(key.split(":")[1]);
const num = (v: CDMRecord[string] | undefined) => (v === null || v === undefined || v === "" ? NaN : Number(v));

/** The actual outcome read from the event's own CDMs (used when the database row is not found). */
function outcomeFromCdms(cdms: CDMRecord[]): { log10: number; high: boolean } | null {
  let final: CDMRecord | null = null;
  for (const c of cdms) if (Number.isFinite(num(c.time_to_tca)) && (!final || num(c.time_to_tca) < num(final.time_to_tca))) final = c;
  if (!final || !(num(final.time_to_tca) < FINAL_WINDOW_DAYS) || !Number.isFinite(num(final.risk))) return null;
  return { log10: num(final.risk), high: num(final.risk) >= HIGH_RISK_LOG10 };
}

/** The database row of an ESA event (ground truth + stored held-out prediction), or null. The search is a substring
 * match, so a short key such as "esa:5" also matches esa:50, esa:500, ...: page through up to 2,000 matches. */
async function findEvent(key: string): Promise<EventSummary | null> {
  for (let offset = 0; offset < 2000; offset += 200) {
    const page = await api.events({ q: key, source: "esa", limit: 200, offset });
    const hit = page.items.find((e) => e.event_key === key);
    if (hit) return hit;
    if (offset + page.items.length >= page.total) break;
  }
  return null;
}

/** A random labelled ESA event whose actual outcome was (or was not) high risk. */
async function randomEvent(highRisk: boolean): Promise<EventSummary> {
  const first = await api.events({ source: "esa", high_risk: highRisk, limit: 1 });
  if (!first.total) throw new Error("no matching events in the database");
  const page = await api.events({ source: "esa", high_risk: highRisk, limit: 1, offset: Math.floor(Math.random() * first.total) });
  if (!page.items[0]) throw new Error("could not pick an event; try again");
  return page.items[0];
}

function Outcome({ run }: { run: Run }) {
  const { res, ev, key } = run;
  const p = res.prediction;
  const fallback = ev ? null : outcomeFromCdms(run.cdms);
  const said = (high: boolean) => (high ? "high risk: the final CDM was ≥ −6" : "not high risk: the final CDM was below −6");
  const actual = ev
    ? ev.eligible
      ? { value: fmtLogPc(ev.final_log10_pc), detail: said(!!ev.high_risk) }
      : { value: "unknown", detail: "no valid final CDM within 1 day of TCA" }
    : fallback
      ? { value: fmtLogPc(fallback.log10), detail: said(fallback.high) }
      : { value: "unknown", detail: "no final CDM within 1 day of TCA" };
  const heldOut = ev?.eligible && ev.scoring_mode === "out_of_fold" && ev.recommendation;
  return (
    <div className="mt-5" aria-live="polite">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="text-sm text-ink-2">
          ESA event <span className="font-medium text-ink">{key}</span>: the model read the {res.n_input_cdms} of {res.n_cdms} CDMs issued at least{" "}
          {res.cutoff_days} days before closest approach.
        </p>
        <RecommendationBadge rec={p.recommendation} large />
      </div>
      <p className="mt-1 text-sm">
        <span className="font-medium">Why “{STATUS[p.recommendation].label.toLowerCase()}”:</span> {minusSigns(p.recommendation_reason)}.
        {p.ood && p.ood_reasons.length > 0 && <> Unusual input: {minusSigns(p.ood_reasons.join("; "))}.</>}
      </p>
      <div className="mt-3 grid grid-cols-2 gap-4 lg:grid-cols-4">
        <StatTile label="Chance of high risk" value={fmtPct(p.p_high_risk)} detail={`alarm ${p.high_risk_alarm ? "raised" : "not raised"} (threshold ${fmtPct(p.decision_threshold, 1)})`} />
        <StatTile label="Forecast final log10 Pc" value={fmtNum(p.predicted_log10_pc)} detail={`90% interval ${fmtInterval(p.interval_low, p.interval_high)}`} />
        <StatTile label="Latest warning used" value={fmtLogPc(p.latest_input_log10_pc)} detail="log10 Pc of the last CDM before the cutoff" />
        <StatTile label="What actually happened" value={actual.value} detail={actual.detail} />
      </div>
      <p className="mt-3 text-xs text-ink-2">
        {!ev ? (
          run.note
        ) : ev.eligible ? (
          <>
            This event helped train the deployed model, so this live score is in-sample.
            {heldOut && (
              <>
                {" "}Held-out prediction from a model that never saw it: {STATUS[ev.recommendation!].label.toLowerCase()}, chance of high risk{" "}
                {fmtPct(ev.p_high_risk)}, forecast {fmtNum(ev.predicted_log10_pc)} {fmtInterval(ev.interval_low, ev.interval_high)}.
              </>
            )}
          </>
        ) : (
          "This event was not used for training, so the prediction is out-of-sample."
        )}{" "}
        <Link to={ev ? `/events/${ev.id}` : `/events?q=${encodeURIComponent(key)}`} className="font-medium text-ink underline">
          {ev ? "Open the event" : "Find it in Events"}
        </Link>
      </p>
    </div>
  );
}

export function TryPrediction() {
  const [id, setId] = useState("");
  const [busy, setBusy] = useState<Busy>(null);
  const [error, setError] = useState<string | null>(null);
  const [run, setRun] = useState<Run | null>(null);

  const score = async (which: Exclude<Busy, null>, pick: () => Promise<{ n: number | undefined; ev?: EventSummary }>) => {
    setBusy(which);
    setError(null);
    try {
      const { n, ev } = await pick();
      const ex = await api.example(n);
      const [res, row] = await Promise.all([
        api.predict({ cdms: ex.cdms, label: null, save: false }),
        ev ? Promise.resolve(ev) : findEvent(ex.event_key),
      ]);
      setRun({ key: ex.event_key, res, ev: row, cdms: ex.cdms, note: ex.note });
    } catch (e) {
      setRun(null); // an old result next to the new error would read as its answer
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  };

  const submit = (e: FormEvent) => {
    e.preventDefault();
    void score("id", async () => {
      if (id.trim() === "") return { n: undefined };
      const n = Number(id.trim());
      if (!(Number.isInteger(n) && n >= 0)) throw new Error("the ESA event id is a whole number, e.g. 3920");
      return { n };
    });
  };
  const random = (highRisk: boolean) =>
    void score(highRisk ? "high" : "low", async () => {
      const ev = await randomEvent(highRisk);
      return { n: esaNumber(ev.event_key), ev };
    });

  return (
    <section className="panel p-5 sm:p-6">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="text-base font-semibold">Try a prediction</h2>
        <Link to="/predict" className="text-sm text-ink-2 underline hover:text-ink">
          Use your own CDMs
        </Link>
      </div>
      <p className="mt-0.5 text-sm text-ink-2">
        Run the model live on a real ESA event. It reads only the CDMs issued at least 2 days before closest approach,
        forecasts the final collision risk and recommends an action. Nothing is saved.
      </p>
      <form onSubmit={submit} className="mt-4 flex flex-wrap items-end gap-3">
        <Field label="ESA event id (blank: a high-risk example)">
          <input className={`${inputClass} w-56`} value={id} onChange={(e) => setId(e.target.value)} inputMode="numeric" placeholder="e.g. 3920" />
        </Field>
        <button type="submit" className={primaryButton} disabled={busy !== null}>
          {busy === "id" ? "Predicting…" : "Predict now"}
        </button>
        <button type="button" className={secondaryButton} onClick={() => random(true)} disabled={busy !== null}>
          {busy === "high" ? "Predicting…" : "Random high-risk event"}
        </button>
        <button type="button" className={secondaryButton} onClick={() => random(false)} disabled={busy !== null}>
          {busy === "low" ? "Predicting…" : "Random low-risk event"}
        </button>
      </form>
      {error && (
        <div className="mt-4">
          <ErrorBox error={error} />
        </div>
      )}
      {run && <Outcome run={run} />}
    </section>
  );
}
