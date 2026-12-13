// "Model evaluation" page for the Satellite Inspector PDF: every trained model's F2, recall, precision, accuracy and
// PR-AUC, from the saved results (/api/reports/metrics) and the bridge model's own CV (/api/orbital/bridge), plus why
// LightGBM is used. Numbers match the website's Model evaluation page.
import type { jsPDF } from "jspdf";
import { api, type BridgeSummary } from "../api";
import { results, type Res } from "../components/F2Comparison";

const pct = (v: number | null | undefined) => (v == null ? "-" : `${(100 * v).toFixed(1)}%`);
const n3 = (v: number | null | undefined) => (v == null ? "-" : v.toFixed(3));
const acc = (r: { tp: number | null; fp: number | null; fn: number | null }, total: number) =>
  r.tp == null || r.fp == null || r.fn == null ? null : (total - r.fp - r.fn) / total;

interface PdfRow { model: string; kind: string; f2: number | null; f2test: number | null; recall: number | null; precision: number | null; accuracy: number | null; prauc: number | null; missed: number | null; alarms: number | null; bold?: boolean }

export async function addModelPage(doc: jsPDF, aiNote: string): Promise<void> {
  const [rep, bridge] = await Promise.all([api.reports().catch(() => null), api.bridge().catch(() => null as BridgeSummary | null)]);
  doc.addPage();
  let y = 16;
  const text = (t: string, size = 10, bold = false, x = 14, maxWidth = 182) => {
    doc.setFont("helvetica", bold ? "bold" : "normal");
    doc.setFontSize(size);
    const lines = doc.splitTextToSize(t, maxWidth) as string[];
    doc.text(lines, x, y);
    y += lines.length * (size * 0.42 + 1.2) + 0.8;
  };
  text("ASTRAVEX · Model evaluation", 9);
  text("Which model makes the AI prediction, and why", 15, true);
  text("All models were trained and tested on the same 10,460 labelled ESA Kelvins conjunction events (216 high risk, i.e. final Pc of at least 1 in a million), " +
    "using only data issued at least 2 days before closest approach. Grouped 5-fold cross-validation keeps repeat encounters of the same object in one fold. " +
    "The official-test column is ESA's own held-out split (2,167 events, 150 high risk).", 9);
  y += 2;

  const rows: PdfRow[] = [];
  if (rep) {
    const all = [...(rep.phases.phase3?.metrics ?? []), ...(rep.phases.phase4?.metrics ?? []).filter((r) => !["lrp", "lightgbm"].includes(String(r.model)))];
    const cv = results(all, "S2");
    const test = results(all, "S1");
    const t = (m: string) => test.find((r) => r.model === m)?.f2 ?? null;
    const add = (r: Res, label: string, kind: string, bold = false) => rows.push({
      model: label, kind, f2: r.f2, f2test: t(r.model), recall: r.recall, precision: r.precision, accuracy: acc(r, 10460), prauc: r.pr_auc,
      missed: r.fn, alarms: r.tp != null && r.fp != null ? r.tp + r.fp : null, bold,
    });
    const by = (m: string) => cv.find((r) => r.model === m);
    const lrp = by("lrp");
    if (lrp) add(lrp, "LRP rule (not trained)", "ESA baseline");
    for (const [m, label, kind] of [["logistic_regression", "Logistic regression", "Tabular ML"], ["random_forest", "Random forest", "Tabular ML"],
      ["lightgbm", "LightGBM (main model)", "Tabular ML"], ["gru", "GRU", "Deep learning"], ["lstm", "LSTM", "Deep learning"], ["tcn", "TCN", "Deep learning"]] as const) {
      const r = by(m);
      if (r) add(r, label, kind, m === "lightgbm");
    }
  }
  if (bridge) {
    const b = bridge.bridge_oof;
    rows.push({ model: "LightGBM bridge (live AI)", kind: "Tabular ML", f2: b.f2, f2test: null, recall: b.recall, precision: b.precision,
      accuracy: (bridge.events - b.missed - (b.alarms - b.caught)) / bridge.events, prauc: b.pr_auc ?? null, missed: b.missed, alarms: b.alarms, bold: true });
  }

  if (!rows.length) {
    text("Evaluation results are not available from the server right now.", 10);
  } else {
    const xs = [14, 62, 88, 104, 122, 140, 158, 176, 190];
    const head = ["Model", "Type", "F2 (CV)", "F2 (test)", "Recall", "Precision", "Accuracy", "PR-AUC", "Missed"];
    doc.setFontSize(8);
    doc.setFont("helvetica", "bold");
    head.forEach((h, i) => doc.text(h, xs[i], y));
    y += 1.5;
    doc.setDrawColor(180);
    doc.line(14, y, 196, y);
    y += 4;
    const bestF2 = Math.max(...rows.map((r) => r.f2 ?? 0));
    for (const r of rows) {
      if (r.bold) { doc.setFillColor(232, 241, 255); doc.rect(13, y - 3.4, 184, 4.8, "F"); }
      doc.setFont("helvetica", r.bold ? "bold" : "normal");
      [r.model, r.kind, n3(r.f2) + (r.f2 === bestF2 ? " *" : ""), n3(r.f2test), pct(r.recall), pct(r.precision), pct(r.accuracy), n3(r.prauc),
        r.missed == null ? "-" : String(Math.round(r.missed))].forEach((v, i) => doc.text(v, xs[i], y));
      y += 5;
    }
    doc.setFont("helvetica", "normal");
    doc.setFontSize(7.5);
    doc.setTextColor(90);
    text("F2 counts recall 4× more than precision, because missing a dangerous approach is worse than a false alarm. * = highest F2. " +
      "Missed = high-risk events the model did not flag (out of 216). Phase 3 cross-validation rows are the mean of 5 repeats; the deep-learning models were run on 1 repeat.", 7.5);
    doc.setTextColor(0);
  }

  y += 2;
  text("Why accuracy alone is not used", 11, true);
  text("Only 216 of 10,460 events (2.1%) are high risk. A model that always answers \"safe\" is 97.9% accurate yet misses every dangerous event. " +
    "That is why every model above has a similar, high accuracy, and why the models are compared on F2, recall and PR-AUC instead.", 9);
  y += 2;
  text("Why LightGBM", 11, true);
  for (const b of [
    "Best at ranking risk: the highest PR-AUC of all models (0.432 vs 0.371 for the ESA rule), so the riskiest events come first.",
    "Calibrated probabilities (isotonic): a 10% AI risk really means about 1 in 10, which F2 alone does not measure.",
    "Gives a forecast with a 90% interval, which drives the Manoeuvre / Review / No-manoeuvre policy. With that policy it misses the fewest " +
      "high-risk events: 23 of 150 on the official test, against 35 for the ESA rule.",
    "Fast, works on tabular features, and each prediction can be explained (TreeSHAP). The deep-learning models (GRU, LSTM, TCN) scored far lower.",
    "Honest note: on F2 alone, random forest and the calibrated ESA rule score slightly higher (both 0.613, LightGBM 0.593 in CV). " +
      "LightGBM is chosen for ranking, calibration, intervals and explanations, and it is shown beside the physics Pc, never instead of it.",
  ]) text(`-  ${b}`, 9, false, 16, 178);
  y += 2;
  text("Predictions for this satellite", 11, true);
  text(aiNote, 9);

  doc.setFontSize(8);
  doc.setTextColor(110);
  doc.text("Source: saved ASTRAVEX experiment results (research/evaluation_report.md). ESA Kelvins Collision Avoidance Challenge data; Pc threshold 1e-6.", 14, 290, { maxWidth: 182 });
  doc.setTextColor(0);
}
