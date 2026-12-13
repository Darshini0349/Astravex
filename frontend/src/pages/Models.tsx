import { Link } from "react-router";
import { useState } from "react";
import { api, type ModelsResponse, type PackageDescription, type ReportTables, type Row } from "../api";
import { DiffChart, type DiffRow } from "../components/charts";
import { DataTable } from "../components/DataTable";
import { Plot } from "../components/Plot";
import { Card, ChartCard, ErrorBox, inputClass, Loading, Notice, PageHeader } from "../components/ui";
import { fmtDate, fmtInt, fmtNum, fmtPct } from "../lib/format";
import { cssVar } from "../lib/theme";
import { useFetch } from "../lib/useFetch";
import { api as api2 } from "../api";
import { RecommendationBadge as RecBadge } from "../components/ui";

function DecisionRules() {
  return (
    <section className="panel p-5 sm:p-6">
      <h2 className="text-base font-semibold">How a recommendation is decided</h2>
      <p className="mt-1 text-sm text-ink-2">Two rule sets, one per data source. Hover any recommendation badge in the app for the same rule.</p>
      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <div>
          <h3 className="text-sm font-semibold">ESA events: the main model (validation on ESA history, 2015–2019)</h3>
          <ul className="mt-2 space-y-2 text-sm">
            <li><RecBadge rec="MANOEUVRE" /> the whole 90% interval of the forecast final log10 Pc is ≥ −6 (1 in a million).</li>
            <li><RecBadge rec="NO-MANOEUVRE" /> the whole 90% interval is below −6, <em>and</em> the calibrated classifier's P(high risk) is below 12.5%, <em>and</em> all 9 key inputs are inside their training range (0.1–99.9%).</li>
            <li><RecBadge rec="REVIEW REQUIRED" /> everything else: the interval straddles −6, the alarm fires or the event is out of distribution. Cautious by design: close calls go to a human.</li>
          </ul>
          <p className="mt-2 text-xs text-ink-2">Inputs: only CDMs issued at least 2 days before closest approach. Final risks are bimodal, so a 90% interval rarely lies wholly above −6: in practice no ESA event reaches Manoeuvre and the policy works as triage.</p>
        </div>
        <div>
          <h3 className="text-sm font-semibold">Live close approaches (CelesTrak SOCRATES, our SGP4 screen)</h3>
          <ul className="mt-2 space-y-2 text-sm">
            <li><RecBadge rec="MANOEUVRE" /> physics Pc ≥ 1e-4 (1 in 10,000, a common operator threshold): a miss under about 0.46 km.</li>
            <li><RecBadge rec="REVIEW REQUIRED" /> 1e-6 ≤ Pc &lt; 1e-4: a miss of about 0.46–0.79 km.</li>
            <li><RecBadge rec="NO-MANOEUVRE" /> Pc below 1e-6 (ESA's high-risk line): a miss over about 0.79 km.</li>
          </ul>
          <p className="mt-2 text-xs text-ink-2">Physics Pc from the miss distance with an assumed covariance (σ 100 / 300 / 100 m radial / in-track / cross-track per object, 10 m hard-body radius), because public TLEs carry none. Alerts fire for Manoeuvre-level approaches in the next 48 h. AI risk is shown beside the rule, not used to set it.</p>
        </div>
      </div>
    </section>
  );
}

function BridgeCard() {
  const { data: b, error } = useFetch(api2.bridge, "bridge");
  if (error) return <section className="panel p-5 text-sm text-ink-2">Bridge model unavailable: {error}</section>;
  if (!b) return null;
  const rows: [string, (typeof b)["bridge_oof"]][] = [
    ["Bridge model (AI risk)", b.bridge_oof],
    ["Physics rule: latest Pc ≥ 1e-6", b["physics_rule_pc_ge_1e-6"]],
    [`Physics rule, tuned threshold (log10 Pc ≥ ${fmtNum(b.physics_rule_tuned.threshold_log10_pc ?? 0, 2)})`, b.physics_rule_tuned],
  ];
  return (
    <section className="panel p-5 sm:p-6">
      <h2 className="text-base font-semibold">Bridge model: AI risk on live data</h2>
      <p className="mt-1 text-sm text-ink-2">
        A second LightGBM model ({b.version}) trained on the same {fmtInt(b.events)} labelled ESA events ({fmtInt(b.high_risk)} high risk) but with only the
        features a live TLE screen can also compute: miss distance, relative speed, Pc, time to closest approach, both objects' altitude, inclination and
        eccentricity, and the age of the other object's orbit data. Same protocol: latest CDM ≥ 2 days before TCA, {b.cv}, alarm at P ≥ {fmtPct(b.threshold, 1)} (F2-optimal out of fold).
      </p>
      <div className="mt-3 overflow-x-auto">
        <table className="w-full text-sm">
          <thead className="text-left text-xs text-ink-2">
            <tr><th className="py-1 pr-4">Rule</th><th className="pr-4">F2</th><th className="pr-4">Recall</th><th className="pr-4">Precision</th><th className="pr-4">Caught</th><th className="pr-4">Missed</th><th>Alarms</th></tr>
          </thead>
          <tbody className="tabular">
            {rows.map(([name, m]) => (
              <tr key={name} className="border-t border-[var(--border)]">
                <td className="py-1.5 pr-4">{name}</td><td className="pr-4">{fmtNum(m.f2, 3)}</td><td className="pr-4">{fmtPct(m.recall, 1)}</td>
                <td className="pr-4">{fmtPct(m.precision, 1)}</td><td className="pr-4">{fmtInt(m.caught)}</td><td className="pr-4">{fmtInt(m.missed)}</td><td>{fmtInt(m.alarms)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-3 text-sm">
        <strong>Honest result:</strong> {b.wins_on_f2 ? "it beats" : "it does not beat"} the physics rule on F2
        {b.wins_on_recall ? ", though it catches more of the high-risk events (higher recall)" : ""}. PR-AUC {fmtNum(b.bridge_oof.pr_auc ?? 0, 3)} vs {fmtNum(b["physics_rule_pc_ge_1e-6"].pr_auc ?? 0, 3)} for ranking by Pc alone.
        It is shown as a second opinion beside the physics Pc, never instead of it.
      </p>
      <p className="mt-2 text-xs text-ink-2">
        Limits: live Pc uses an assumed covariance because public TLEs include none, while ESA's Pc used real covariances; TLE age stands in for ESA's
        "time since last observation"; approaches under 2 days away are scored as 2 days (the training rule). ESA's events are all LEO missions, so other orbits are extrapolation.
      </p>
    </section>
  );
}

const MODEL_LABELS: Record<string, string> = {
  lrp: "Latest-risk rule (LRP)",
  lrp_calibrated: "LRP, calibrated",
  logistic_regression: "Logistic regression",
  random_forest: "Random forest",
  lightgbm: "LightGBM",
  gru: "GRU",
  lstm: "LSTM",
  tcn: "TCN",
};
const VARIANT_LABELS: Record<string, string> = {
  none: "",
  raw: "raw target",
  clip: "clipped target",
  delta: "change from latest risk",
  clip_l1: "clipped target, L1 loss",
  delta_l1: "change from latest risk, L1 loss",
};
const METRICS: Record<string, { label: string; task: string; higherIsBetter: boolean; note: string }> = {
  f2: { label: "F2 of the high-risk alarm", task: "classification", higherIsBetter: true, note: "recall-weighted: a missed high-risk event costs more than a false alarm" },
  pr_auc: { label: "PR-AUC", task: "classification", higherIsBetter: true, note: "ranking quality of the high-risk score, threshold-free" },
  mae_clip: { label: "MAE of the final log10 Pc (clipped at −10)", task: "regression", higherIsBetter: false, note: "average forecast error in decades of Pc" },
  mse_hr: { label: "MSE on high-risk events", task: "regression", higherIsBetter: false, note: "the ESA challenge's error term, on the events that matter" },
};
const SPLITS: Record<string, { label: string; pool: string }> = {
  S2: { label: "Grouped 5-fold CV (all labelled events)", pool: "r0" },
  S1: { label: "Official ESA test split", pool: "official" },
};
const POOLS: [string, string, string][] = [
  ["S2", "r0", "Grouped CV"],
  ["S1", "official", "Official test"],
  ["S4", "2016", "2016"],
  ["S4", "2017", "2017"],
  ["S4", "2018", "2018"],
  ["S4", "all years", "Chronological, all years"],
];

const num = (v: Row[string] | undefined) => (typeof v === "number" ? v : null);
const modelLabel = (r: Row) => {
  const m = MODEL_LABELS[String(r.model)] ?? String(r.model);
  const v = VARIANT_LABELS[String(r.variant)] ?? String(r.variant);
  return v ? `${m} (${v})` : m;
};

// ------------------------------------------------------------------------------------------------ package

function binLabel(k: number, edges: number[], clip: number): string {
  if (k === 0) return `≤ ${fmtNum(clip, 0)} (floor)`;
  const lo = k === 1 ? clip : edges[k - 2];
  return k === edges.length + 1 ? `≥ ${fmtNum(lo, 0)}` : `${fmtNum(lo, 0)} to ${fmtNum(edges[k - 1], 0)}`;
}

function PackageCard({ pkg }: { pkg: PackageDescription }) {
  const r = pkg.regressor;
  const clip = r.clip ?? -10;
  const bins = Object.keys(r.conformal_q_by_bin ?? {}).map(Number).sort((a, b) => a - b);
  const groupOf = (k: number) => (r.calibration_bin_groups ?? []).find((g) => g.includes(k)) ?? [k];
  const tau = pkg.policy.manoeuvre_threshold_log10;
  const facts: [string, React.ReactNode][] = [
    ["Training data", `${fmtInt(pkg.n_training_events)} labelled ESA events, ${fmtInt(pkg.n_training_high_risk)} high risk; ${pkg.n_features} features from the CDMs issued ≥ 2 days before TCA`],
    ["High-risk classifier", `${MODEL_LABELS[pkg.classifier.model] ?? pkg.classifier.model} with ${pkg.classifier.calibration} calibration; the alarm is raised at P ≥ ${fmtPct(pkg.classifier.threshold, 1)} (F2-optimal on out-of-fold predictions)`],
    ["Risk forecast", `Median of the final log10 Pc (${r.target === "delta" ? "learned as the change from the latest input risk" : "clipped target"}), with ${fmtPct(1 - r.alpha, 0)} conformalized quantile-regression intervals; out-of-fold coverage ${fmtPct(r.oof_coverage)}`],
    [
      "Decision policy",
      <>
        Manoeuvre when the whole interval is at or above {fmtNum(tau, 0)}; no manoeuvre when it lies entirely below; otherwise review.
        {pkg.policy.escalate_on_classifier_alarm && " A raised classifier alarm turns a no-manoeuvre into a review."}
        {pkg.policy.escalate_on_ood && " Inputs outside the training range always go to review."}
      </>,
    ],
    ["Out-of-distribution check", `${pkg.ood.features.length} key features compared with their ${fmtPct(pkg.ood.quantiles[0], 1)}–${fmtPct(pkg.ood.quantiles[1], 1)} training range`],
  ];
  return (
    <Card>
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold">Deployed model package</h2>
          <p className="mt-0.5 font-mono text-xs text-ink-2">{pkg.version}</p>
        </div>
        <p className="text-xs text-ink-2">
          Trained {fmtDate(pkg.created_at_utc ?? null)}
          {pkg.code_commit ? ` · commit ${pkg.code_commit.slice(0, 10)}` : ""}
        </p>
      </div>
      <dl className="mt-4 grid gap-x-6 gap-y-3 text-sm md:grid-cols-[12rem_1fr]">
        {facts.map(([k, v]) => (
          <div key={k} className="contents">
            <dt className="text-ink-2">{k}</dt>
            <dd>{v}</dd>
          </div>
        ))}
      </dl>
      {bins.length > 0 && (
        <div className="mt-5">
          <h3 className="text-sm font-semibold">Interval width by latest input risk (Mondrian conformal bins)</h3>
          <p className="mt-0.5 text-xs text-ink-2">
            Each interval is the quantile forecast widened by q, computed separately per bin so coverage holds where risk is high. Bins with fewer than{" "}
            {r.min_bin_size ?? 50} calibration events share q with their neighbours.
          </p>
          <div className="mt-2 overflow-x-auto">
            <DataTable
              rows={bins}
              rowKey={(k) => k}
              caption="Conformal correction by risk bin"
              columns={[
                { key: "b", header: "Latest input log10 Pc", cell: (k) => binLabel(k, r.mondrian_edges, clip) },
                { key: "n", header: "Calibration events", numeric: true, cell: (k) => fmtInt(r.calibration_events_by_bin?.[String(k)]) },
                { key: "g", header: "q computed from", cell: (k) => {
                  const others = groupOf(k).filter((g) => g !== k);
                  return others.length ? `this bin pooled with ${others.map((g) => binLabel(g, r.mondrian_edges, clip)).join(", ")}` : "this bin";
                } },
                { key: "q", header: "q (dex)", numeric: true, cell: (k) => fmtNum(r.conformal_q_by_bin?.[String(k)], 3) },
              ]}
            />
          </div>
        </div>
      )}
    </Card>
  );
}

// ------------------------------------------------------------------------------------------------ evaluation

function Phase5Table({ rows }: { rows: Row[] }) {
  const pools = POOLS.map(([s, p, label]) => ({ label, row: rows.find((r) => r.split === s && r.pool === p) })).filter((p) => p.row);
  const metrics: [string, string, (v: number | null) => string][] = [
    ["n", "Events", fmtInt],
    ["n_high_risk", "High-risk events", fmtInt],
    ["clf_f2", "F2 of the alarm", (v) => fmtNum(v, 3)],
    ["lrp_f2", "F2 of the latest-risk rule", (v) => fmtNum(v, 3)],
    ["clf_pr_auc", "PR-AUC", (v) => fmtNum(v, 3)],
    ["lrp_pr_auc", "PR-AUC of the latest-risk rule", (v) => fmtNum(v, 3)],
    ["clf_brier", "Brier score", (v) => fmtNum(v, 4)],
    ["clf_ece", "Expected calibration error", (v) => fmtNum(v, 4)],
    ["coverage", "Interval coverage (nominal 90%)", (v) => fmtPct(v)],
    ["coverage_high_risk", "Coverage on high-risk events", (v) => fmtPct(v)],
    ["width_median", "Median interval width (dex)", (v) => fmtNum(v, 3)],
    ["point_mae_clip", "MAE of the forecast (dex, clipped)", (v) => fmtNum(v, 3)],
    ["lrp_mae_clip", "MAE of the latest-risk rule", (v) => fmtNum(v, 3)],
    ["ood_rate", "Flagged out of distribution", (v) => fmtPct(v)],
  ];
  if (!pools.length) return null;
  return (
    <Card>
      <h2 className="text-base font-semibold">Held-out performance of the deployed configuration</h2>
      <p className="mt-0.5 text-sm text-ink-2">
        Phase 5: every number comes from models fitted without the events they score. The chronological columns train on earlier years only.
      </p>
      <div className="mt-4 overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-line text-left text-xs text-ink-2">
              <th scope="col" className="py-2 pr-4 font-medium">Metric</th>
              {pools.map((p) => (
                <th key={p.label} scope="col" className="py-2 pl-4 text-right font-medium">{p.label}</th>
              ))}
            </tr>
          </thead>
          <tbody className="tabular">
            {metrics.map(([k, label, f]) => (
              <tr key={k} className="border-b border-line last:border-0">
                <th scope="row" className="py-2 pr-4 text-left font-normal text-ink-2">{label}</th>
                {pools.map((p) => (
                  <td key={p.label} className="py-2 pl-4 text-right">{f(num(p.row?.[k]))}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}

function PolicyTable({ rows }: { rows: Row[] }) {
  const [pool, setPool] = useState("S2|r0");
  const [s, p] = pool.split("|");
  const sel = rows.filter((r) => r.split === s && r.pool === p);
  if (!rows.length) return null;
  const cnt = (r: Row, k: string) => fmtInt(num(r[k]));
  return (
    <Card>
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold">Decision policies compared</h2>
          <p className="mt-0.5 max-w-3xl text-sm text-ink-2">
            How each policy routes the events, and where the actually high-risk events end up. Two-way rules never ask for review, so every error is
            either a missed event or a false manoeuvre.
          </p>
        </div>
        <label className="flex flex-col gap-1 text-xs text-ink-2">
          Evaluation
          <select className={inputClass} value={pool} onChange={(e) => setPool(e.target.value)}>
            {POOLS.map(([sp, pl, label]) => (
              <option key={`${sp}|${pl}`} value={`${sp}|${pl}`}>{label}</option>
            ))}
          </select>
        </label>
      </div>
      <div className="mt-4 overflow-x-auto">
        <DataTable
          rows={sel}
          rowKey={(r) => String(r.policy)}
          caption="Decision policies"
          empty="No policy evaluation for this selection."
          columns={[
            { key: "p", header: "Policy", cell: (r) => <span className={String(r.policy).startsWith("deployed") ? "font-semibold" : ""}>{String(r.policy)}</span> },
            { key: "m", header: "Manoeuvre", numeric: true, title: "events (of which actually high risk)", cell: (r) => `${cnt(r, "n_manoeuvre")} (${cnt(r, "high_risk_in_manoeuvre")})` },
            { key: "r", header: "Review", numeric: true, title: "events (of which actually high risk)", cell: (r) => `${cnt(r, "n_review")} (${cnt(r, "high_risk_in_review")})` },
            { key: "n", header: "No manoeuvre", numeric: true, title: "events (of which actually high risk)", cell: (r) => `${cnt(r, "n_no_manoeuvre")} (${cnt(r, "high_risk_in_no_manoeuvre")})` },
            { key: "rr", header: "Review rate", numeric: true, cell: (r) => fmtPct(num(r.review_rate)) },
            { key: "mh", header: "Missed high risk", numeric: true, title: "high-risk events recommended 'no manoeuvre'", cell: (r) => `${cnt(r, "missed_high_risk")} (${fmtPct(num(r.missed_high_risk_rate))})` },
            { key: "fm", header: "False manoeuvres", numeric: true, cell: (r) => cnt(r, "false_manoeuvres") },
          ]}
        />
      </div>
      <p className="mt-2 text-xs text-ink-2">Counts in brackets are the events that were actually high risk.</p>
    </Card>
  );
}

function Comparisons({ tables }: { tables: ReportTables["phases"] }) {
  const [split, setSplit] = useState("S2");
  const [metric, setMetric] = useState("f2");
  const m = METRICS[metric];
  const digits = metric === "mse_hr" ? 2 : 3;
  const pick = (rows: Row[] | undefined) => (rows ?? []).filter((r) => r.split === split && r.metric === metric && Number(r.repeat ?? 0) === 0);
  const toDiff = (r: Row, label: string): DiffRow => ({ key: label, label, diff: Number(r.diff), lo: Number(r.ci_low), hi: Number(r.ci_high) });
  const p3 = pick(tables.phase3?.paired).map((r) => toDiff(r, modelLabel(r)));
  const p4 = pick(tables.phase4?.paired)
    .sort((a, b) => String(a.reference).localeCompare(String(b.reference)) * -1 || String(a.model).localeCompare(String(b.model)))
    .map((r) => toDiff(r, `${MODEL_LABELS[String(r.model)] ?? r.model} vs ${MODEL_LABELS[String(r.reference)] ?? r.reference}`));
  const lrpRow = (tables.phase3?.metrics ?? []).find((r) => r.split === split && r.pool === SPLITS[split].pool && r.model === "lrp" && r.task === m.task);
  const lrpValue = num(lrpRow?.[metric]);
  if (!p3.length && !p4.length) return null;
  return (
    <section>
      <h2 className="text-lg font-semibold">Why this model</h2>
      <p className="mt-0.5 max-w-3xl text-sm text-ink-2">
        Paired bootstrap comparisons on the same events. The latest-risk rule (forecast = the latest input CDM's risk) is a strong baseline: a model has to beat
        it to earn its place.
      </p>
      <div className="mt-4 flex flex-wrap items-end gap-3">
        <label className="flex flex-col gap-1 text-xs text-ink-2">
          Evaluation
          <select className={inputClass} value={split} onChange={(e) => setSplit(e.target.value)}>
            {Object.entries(SPLITS).map(([k, v]) => (
              <option key={k} value={k}>{v.label}</option>
            ))}
          </select>
        </label>
        <label className="flex flex-col gap-1 text-xs text-ink-2">
          Metric
          <select className={inputClass} value={metric} onChange={(e) => setMetric(e.target.value)}>
            {Object.entries(METRICS).map(([k, v]) => (
              <option key={k} value={k}>{v.label}</option>
            ))}
          </select>
        </label>
        <p className="pb-2 text-xs text-ink-2">
          {m.higherIsBetter ? "Higher is better" : "Lower is better"}: {m.note}.{lrpValue !== null && ` LRP scores ${fmtNum(lrpValue, digits)} here.`}
        </p>
      </div>
      <div className="mt-4 grid gap-6 xl:grid-cols-2">
        <DiffChart
          title="Phase 3: feature-based models vs the latest-risk rule"
          subtitle="Tabular models on 192 engineered CDM-history features."
          rows={p3}
          metricLabel={m.label}
          higherIsBetter={m.higherIsBetter}
          digits={digits}
        />
        <DiffChart
          title="Phase 4: sequence models vs LRP and LightGBM"
          subtitle="Recurrent and convolutional networks reading the raw CDM sequence."
          rows={p4}
          metricLabel={m.label}
          higherIsBetter={m.higherIsBetter}
          digits={digits}
        />
      </div>
    </section>
  );
}

function ImportanceChart({ rows }: { rows: Row[] }) {
  const targets = [...new Set(rows.map((r) => String(r.target)))];
  const [target, setTarget] = useState(targets[0] ?? "");
  const sel = rows.filter((r) => String(r.target) === target).sort((a, b) => Number(b.mean_abs_shap) - Number(a.mean_abs_shap));
  if (!rows.length) return null;
  const short = (s: string) => (s.length > 58 ? `${s.slice(0, 56)}…` : s);
  const ordered = [...sel].reverse();
  const data = () => [
    {
      type: "bar", orientation: "h",
      x: ordered.map((r) => Number(r.mean_abs_shap)),
      y: ordered.map((r, i) => `${short(String(r.description))}${"​".repeat(i)}`),
      marker: { color: cssVar("--series-1"), cornerradius: 4 },
      width: 0.6,
      customdata: ordered.map((r) => [String(r.feature), String(r.family)]),
      hovertemplate: "%{customdata[0]} (%{customdata[1]})<br>mean |SHAP| %{x:.3f}<extra></extra>",
    },
  ];
  const layout = () => ({
    xaxis: { title: { text: `Mean absolute TreeSHAP contribution, ${target}` }, rangemode: "tozero" },
    yaxis: { automargin: true, tickfont: { size: 11, color: cssVar("--ink-2") } },
    margin: { l: 8, r: 16, t: 8, b: 44 },
    bargap: 0.35,
  });
  return (
    <ChartCard
      title="What the model relies on"
      subtitle={
        <span className="flex flex-wrap items-center gap-3">
          <span>Global feature importance of the model fitted on the official training split (top {sel.length}).</span>
          <select className={inputClass} value={target} onChange={(e) => setTarget(e.target.value)} aria-label="Model component">
            {targets.map((t) => (
              <option key={t} value={t}>{t}</option>
            ))}
          </select>
        </span>
      }
      chart={<Plot data={data} layout={layout} height={Math.max(300, 26 * sel.length + 70)} ariaLabel={`Top ${sel.length} features by mean absolute SHAP for the ${target}`} />}
      table={
        <DataTable
          rows={sel}
          rowKey={(r) => String(r.feature)}
          columns={[
            { key: "f", header: "Feature", cell: (r) => <span title={String(r.feature)}>{String(r.description)}</span> },
            { key: "g", header: "Family", cell: (r) => String(r.family) },
            { key: "v", header: "Mean |SHAP|", numeric: true, cell: (r) => fmtNum(num(r.mean_abs_shap), 4) },
          ]}
        />
      }
    />
  );
}

function Versions({ m }: { m: ModelsResponse }) {
  const kinds: Record<string, string> = { deployed: "Deployed package", out_of_fold: "Out-of-fold scores (grouped CV)" };
  return (
    <Card>
      <h2 className="text-base font-semibold">Registered versions</h2>
      <p className="mt-0.5 text-sm text-ink-2">
        Versions whose predictions are stored in the database. Packages on disk: {m.available_on_disk.length ? m.available_on_disk.join(", ") : "none"}.
      </p>
      <div className="mt-3 overflow-x-auto">
        <DataTable
          rows={m.registered}
          rowKey={(v) => v.version}
          caption="Registered model versions"
          empty="No version registered yet: run the bootstrap command."
          columns={[
            { key: "v", header: "Version", cell: (v) => <span className="font-mono text-xs">{v.version}</span> },
            { key: "k", header: "Kind", cell: (v) => kinds[v.kind] ?? v.kind },
            { key: "a", header: "Active", cell: (v) => (v.is_active ? "yes" : "") },
            { key: "r", header: "Registered", cell: (v) => fmtDate(v.registered_at) },
          ]}
        />
      </div>
    </Card>
  );
}

export default function Models() {
  const models = useFetch(api.models, "models");
  const reports = useFetch(api.reports, "reports");
  const t = reports.data?.phases ?? {};
  return (
    <div>
      <PageHeader title="Models" subtitle="The deployed model package, how it was evaluated, and why it was chosen over the alternatives." actions={<Link to="/evaluation" className="btn btn-secondary text-sm">Full evaluation report →</Link>} />
      <div className="flex flex-col gap-6">
        <DecisionRules />
        <BridgeCard />
        {models.error && <ErrorBox error={models.error} onRetry={models.reload} />}
        {!models.data && !models.error && <Loading />}
        {models.data?.load_error && (
          <Notice tone="error" title="No model package loaded">
            {models.data.load_error}
          </Notice>
        )}
        {models.data?.loaded && <PackageCard pkg={models.data.loaded} />}

        {reports.error && <ErrorBox error={reports.error} onRetry={reports.reload} />}
        {reports.data && Object.keys(t).length === 0 && (
          <Notice title="No evaluation results">Run the Phase 3–5 experiments to populate data/experiments; the tables appear here automatically.</Notice>
        )}
        {t.phase5?.metrics && <Phase5Table rows={t.phase5.metrics} />}
        {t.phase5?.policy && <PolicyTable rows={t.phase5.policy} />}
        <Comparisons tables={t} />
        {t.phase5?.importance && <ImportanceChart rows={t.phase5.importance} />}
        {models.data && <Versions m={models.data} />}
      </div>
    </div>
  );
}
