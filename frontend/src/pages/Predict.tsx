import { useMemo, useState } from "react";
import { Link } from "react-router";
import { api, apiKey, ApiError, type CDMRecord, type PredictResponse, type PredictTemplate } from "../api";
import { ExplanationChart, RiskHistoryChart, type HistoryPoint } from "../components/charts";
import { DataTable } from "../components/DataTable";
import { Card, ErrorBox, Field, inputClass, Loading, Notice, PageHeader, primaryButton, RecommendationBadge, secondaryButton, StatTile } from "../components/ui";
import { csvToRecords, download, recordsToCsv } from "../lib/csv";
import { fmtDays, fmtInterval, fmtLogPc, fmtNum, fmtPct, minusSigns } from "../lib/format";
import { useFetch } from "../lib/useFetch";

const MAX_CDMS = 500;

/** One CDM per line: readable, and still valid JSON. */
const toJsonLines = (records: CDMRecord[]) => `[\n${records.map((r) => JSON.stringify(r)).join(",\n")}\n]`;

function parseRecords(text: string): CDMRecord[] {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch (e) {
    throw new Error(`the CDMs are not valid JSON (${e instanceof Error ? e.message : String(e)})`);
  }
  const list = Array.isArray(parsed) ? parsed : (parsed as { cdms?: unknown })?.cdms;
  if (!Array.isArray(list) || !list.length) throw new Error("expected a JSON array with at least one CDM object");
  if (list.some((r) => r === null || typeof r !== "object" || Array.isArray(r))) throw new Error("every CDM must be a JSON object of field: value");
  if (list.length > MAX_CDMS) throw new Error(`at most ${MAX_CDMS} CDMs per request`);
  return list as CDMRecord[];
}

function ColumnReference({ tpl }: { tpl: PredictTemplate }) {
  return (
    <details className="panel p-5 sm:p-6">
      <summary className="cursor-pointer text-sm font-medium">
        Accepted CDM fields ({tpl.columns.length}, ESA Kelvins names)
      </summary>
      <p className="mt-2 text-sm text-ink-2">
        Only <code>time_to_tca</code> (days) and <code>risk</code> (log10 Pc) are required. Missing fields are treated as unknown, as in the ESA
        data; the more complete the CDMs, the more reliable the forecast. <code>t_</code> fields describe the protected (target) object,{" "}
        <code>c_</code> fields the chaser.
      </p>
      <div className="mt-3 max-h-96 overflow-auto">
        <DataTable
          rows={tpl.columns}
          rowKey={(c) => c.name}
          caption="Accepted CDM fields"
          columns={[
            { key: "n", header: "Field", cell: (c) => <code className="text-xs">{c.name}</code> },
            { key: "u", header: "Unit", cell: (c) => <span className="text-ink-2">{c.unit || "—"}</span> },
            { key: "g", header: "Group", cell: (c) => <span className="text-ink-2">{c.group.replace(/_/g, " ")}</span> },
            { key: "d", header: "Description", cell: (c) => <span className="text-ink-2">{c.description}</span> },
            { key: "r", header: "Required", cell: (c) => (c.required ? "yes" : "") },
          ]}
        />
      </div>
    </details>
  );
}

function Result({ res, cdms, threshold }: { res: PredictResponse; cdms: CDMRecord[]; threshold: number }) {
  const p = res.prediction;
  const history: HistoryPoint[] = useMemo(
    () =>
      cdms
        .map((r) => ({ t: Number(r.time_to_tca), pc: r.risk === null || r.risk === undefined ? NaN : Number(r.risk) }))
        .filter((r) => Number.isFinite(r.t))
        .map((r) => ({ time_to_tca: r.t, log10_pc: Number.isFinite(r.pc) ? r.pc : null, is_input: r.t >= res.cutoff_days, is_final: false })),
    [cdms, res.cutoff_days],
  );
  return (
    <section className="mt-8" aria-live="polite">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold">Result</h2>
          <p className="text-sm text-ink-2">
            Model {res.model_version}; {res.n_input_cdms} of {res.n_cdms} CDMs were issued at least {res.cutoff_days} days before TCA and used.
          </p>
        </div>
        <RecommendationBadge rec={p.recommendation} large />
      </div>
      <div className="flex flex-col gap-3">
        <Notice title={`Why “${p.recommendation.toLowerCase()}”`}>
          {minusSigns(p.recommendation_reason)}.{p.ood && p.ood_reasons.length > 0 && <> Out-of-distribution input: {minusSigns(p.ood_reasons.join("; "))}.</>}
        </Notice>
        {res.warnings.length > 0 && (
          <Notice tone="warning" title="Input notes">
            <ul className="list-disc pl-5">
              {res.warnings.map((w) => (
                <li key={w}>{minusSigns(w)}</li>
              ))}
            </ul>
          </Notice>
        )}
        {res.event_id !== null && (
          <Notice title="Saved">
            The event, its CDMs and this prediction were stored. <Link to={`/events/${res.event_id}`} className="font-medium text-ink underline">Open the event page</Link> to record a review.
          </Notice>
        )}
      </div>
      <div className="mt-4 grid grid-cols-2 gap-4 lg:grid-cols-4">
        <StatTile label="P(high risk)" value={fmtPct(p.p_high_risk)} detail={`alarm ${p.high_risk_alarm ? "raised" : "not raised"} (threshold ${fmtPct(p.decision_threshold, 1)})`} />
        <StatTile label="Forecast final log10 Pc" value={fmtNum(p.predicted_log10_pc)} detail={`90% interval ${fmtInterval(p.interval_low, p.interval_high)}`} />
        <StatTile label="Latest input log10 Pc" value={fmtLogPc(p.latest_input_log10_pc)} detail={`threshold for high risk: ${fmtNum(threshold, 0)}`} />
        <StatTile label="Input CDMs" value={res.n_input_cdms} detail={`latest issued ${fmtDays(Math.min(...history.filter((h) => h.is_input).map((h) => h.time_to_tca)))} before TCA`} />
      </div>
      <div className="mt-6 grid gap-6 xl:grid-cols-5">
        <div className="xl:col-span-3">
          <RiskHistoryChart
            cdms={history}
            cutoff={res.cutoff_days}
            threshold={threshold}
            forecast={{ point: p.predicted_log10_pc, low: p.interval_low, high: p.interval_high }}
            title="Submitted risk history"
          />
        </div>
        <div className="xl:col-span-2">
          <ExplanationChart contributions={res.explanation.contributions} baseValue={res.explanation.base_value} />
        </div>
      </div>
    </section>
  );
}

export default function Predict() {
  const tpl = useFetch(api.template, "template");
  const [text, setText] = useState("");
  const [origin, setOrigin] = useState<string | null>(null);
  const [exampleKey, setExampleKey] = useState("");
  const [label, setLabel] = useState("");
  const [save, setSave] = useState(false);
  const [key, setKey] = useState(apiKey.get());
  const [needKey, setNeedKey] = useState(false);
  const [busy, setBusy] = useState<"example" | "predict" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<{ res: PredictResponse; cdms: CDMRecord[] } | null>(null);

  const loadExample = async () => {
    setBusy("example");
    setError(null);
    try {
      const n = exampleKey.trim() === "" ? undefined : Number(exampleKey);
      if (n !== undefined && !(Number.isInteger(n) && n >= 0)) throw new Error("the ESA event id is a whole number, e.g. 3920");
      const ex = await api.example(n);
      setText(toJsonLines(ex.cdms));
      setOrigin(`ESA event ${ex.event_key}, ${ex.cdms.length} CDMs. ${ex.note}`);
      setLabel((l) => l || `ESA ${ex.event_key} (example)`);
      setResult(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  };

  const loadFile = async (file: File) => {
    setError(null);
    try {
      const content = await file.text();
      const records = /\.json$/i.test(file.name) ? parseRecords(content) : csvToRecords(content);
      if (records.length > MAX_CDMS) throw new Error(`at most ${MAX_CDMS} CDMs per request`);
      setText(toJsonLines(records));
      setOrigin(`${file.name}: ${records.length} CDMs.`);
      setResult(null);
    } catch (e) {
      setError(`Could not read ${file.name}: ${e instanceof Error ? e.message : String(e)}`);
    }
  };

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    let cdms: CDMRecord[];
    try {
      cdms = parseRecords(text);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      return;
    }
    setBusy("predict");
    apiKey.set(key.trim());
    try {
      const res = await api.predict({ cdms, label: label.trim() || null, save });
      setResult({ res, cdms });
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) setNeedKey(true);
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(null);
    }
  };

  return (
    <div>
      <PageHeader
        title="Predict"
        subtitle="Score the CDM history of one conjunction event: the forecast of its final risk, a 90% interval, the recommendation and the features behind it."
      />
      {tpl.error && <ErrorBox error={tpl.error} onRetry={tpl.reload} />}
      {!tpl.data && !tpl.error && <Loading />}
      {tpl.data && (
        <>
          <form onSubmit={submit} className="flex flex-col gap-5">
            <Card>
              <h2 className="text-base font-semibold">1. CDMs</h2>
              <p className="mt-0.5 text-sm text-ink-2">
                Load a real ESA event, upload a CSV or JSON file, or paste a JSON array (one object per CDM). CDMs issued less than{" "}
                {tpl.data.cutoff_days} days before TCA are shown but not used.
              </p>
              <div className="mt-4 flex flex-wrap items-end gap-3">
                <Field label="ESA event id (blank: a high-risk example)">
                  <input className={`${inputClass} w-56`} value={exampleKey} onChange={(e) => setExampleKey(e.target.value)} inputMode="numeric" placeholder="e.g. 3920" />
                </Field>
                <button type="button" className={secondaryButton} onClick={loadExample} disabled={busy !== null}>
                  {busy === "example" ? "Loading…" : "Load ESA event"}
                </button>
                <label className={`${secondaryButton} cursor-pointer`}>
                  Upload CSV / JSON
                  <input
                    type="file"
                    accept=".csv,.json,text/csv,application/json"
                    className="sr-only"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) void loadFile(f);
                      e.target.value = "";
                    }}
                  />
                </label>
                <button
                  type="button"
                  className={secondaryButton}
                  onClick={() => download("sw5_cdm_template.csv", recordsToCsv(tpl.data!.columns.map((c) => c.name)))}
                >
                  Download CSV template
                </button>
              </div>
              {origin && <p className="mt-3 text-xs text-ink-2">{origin}</p>}
              <label className="mt-3 flex flex-col gap-1 text-sm">
                <span className="sr-only">CDMs as JSON</span>
                <textarea
                  className={`${inputClass} font-mono text-xs`}
                  rows={10}
                  value={text}
                  onChange={(e) => setText(e.target.value)}
                  spellCheck={false}
                  placeholder={'[\n{"time_to_tca": 6.1, "risk": -7.2, "miss_distance": 1200, "c_object_type": "DEBRIS"},\n{"time_to_tca": 4.0, "risk": -6.4, "miss_distance": 640}\n]'}
                />
              </label>
            </Card>

            <Card>
              <h2 className="text-base font-semibold">2. Options</h2>
              <div className="mt-3 flex flex-wrap items-end gap-4">
                <Field label="Label (optional)">
                  <input className={`${inputClass} w-72`} value={label} onChange={(e) => setLabel(e.target.value)} maxLength={120} placeholder="e.g. Sentinel-X vs debris 2026-12-08" />
                </Field>
                <label className="flex items-center gap-2 pb-2 text-sm">
                  <input type="checkbox" checked={save} onChange={(e) => setSave(e.target.checked)} />
                  Save the event for review
                </label>
                {(save || needKey) && (
                  <Field label="API key">
                    <input className={`${inputClass} w-56`} type="password" value={key} onChange={(e) => setKey(e.target.value)} autoComplete="off" />
                  </Field>
                )}
              </div>
              {(save || needKey) && <p className="mt-2 text-xs text-ink-2">Saving needs the API key when the server sets SW5_API_KEY. The key is kept for this browser session only.</p>}
              {error && (
                <div className="mt-4">
                  <ErrorBox error={error} />
                </div>
              )}
              <div className="mt-4">
                <button type="submit" className={primaryButton} disabled={busy !== null || !text.trim()}>
                  {busy === "predict" ? "Scoring…" : "Score event"}
                </button>
              </div>
            </Card>
          </form>

          {result && <Result res={result.res} cdms={result.cdms} threshold={tpl.data.high_risk_threshold} />}

          <div className="mt-8">
            <ColumnReference tpl={tpl.data} />
          </div>
        </>
      )}
    </div>
  );
}
