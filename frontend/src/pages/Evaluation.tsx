// Model evaluation report: renders the same Markdown as research/evaluation_report.md (copied into src/content by
// `python -m ml.evaluation.report_evaluation`). A tiny renderer for the subset that report uses: headings, paragraphs,
// lists, tables, **bold**, *italic* and `code`.
import { Fragment, type ReactNode } from "react";
import md from "../content/evaluation_report.md?raw";
import { PageHeader } from "../components/ui";
import { F2Comparison } from "../components/F2Comparison";

function inline(text: string): ReactNode[] {
  const out: ReactNode[] = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*|\\\*)/g;
  let last = 0;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(text.slice(last, m.index));
    const t = m[0];
    if (t === "\\*") out.push("*");
    else if (t.startsWith("**")) out.push(<strong key={m.index} className="font-semibold text-ink">{t.slice(2, -2)}</strong>);
    else if (t.startsWith("`")) out.push(<code key={m.index} className="rounded bg-white/5 px-1 py-0.5 text-[0.85em]">{t.slice(1, -1)}</code>);
    else out.push(<em key={m.index}>{t.slice(1, -1)}</em>);
    last = m.index + t.length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

const cells = (row: string) => row.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());

function render(src: string): ReactNode[] {
  const lines = src.split(/\r?\n/);
  const out: ReactNode[] = [];
  let i = 0;
  while (i < lines.length) {
    const l = lines[i];
    if (!l.trim()) { i++; continue; }
    if (l.startsWith("# ")) { i++; continue; } // the page header shows the title
    if (l.startsWith("## ")) { out.push(<h2 key={i} className="mt-8 text-lg font-semibold">{inline(l.slice(3))}</h2>); i++; continue; }
    if (l.startsWith("### ")) { out.push(<h3 key={i} className="mt-5 text-base font-semibold">{inline(l.slice(4))}</h3>); i++; continue; }
    if (l.startsWith("|")) {
      const rows: string[] = [];
      while (i < lines.length && lines[i].startsWith("|")) rows.push(lines[i++]);
      const head = cells(rows[0]);
      const body = rows.slice(2).map(cells);
      out.push(
        <div key={i} className="mt-3 overflow-x-auto rounded-[10px] border border-[var(--panel-border)]">
          <table className="w-full text-sm">
            <thead><tr className="bg-white/[0.03] text-left text-xs text-ink-2">{head.map((h, k) => <th key={k} className="whitespace-nowrap px-3 py-2 font-medium">{inline(h)}</th>)}</tr></thead>
            <tbody>{body.map((r, j) => (
              <tr key={j} className="border-t border-[var(--panel-border)]">
                {r.map((c, k) => <td key={k} className={`px-3 py-1.5 ${k === 0 ? "" : "tabular-nums"}`}>{inline(c)}</td>)}
              </tr>
            ))}</tbody>
          </table>
        </div>,
      );
      continue;
    }
    if (/^[*-] /.test(l)) {
      const items: string[] = [];
      while (i < lines.length && /^[*-] /.test(lines[i])) items.push(lines[i++].slice(2));
      out.push(<ul key={i} className="mt-3 list-disc space-y-1 pl-5 text-sm">{items.map((t, k) => <li key={k}>{inline(t)}</li>)}</ul>);
      continue;
    }
    const para: string[] = [];
    while (i < lines.length && lines[i].trim() && !/^(#|\||[*-] )/.test(lines[i])) para.push(lines[i++]);
    out.push(<p key={i} className="mt-3 text-sm leading-relaxed text-ink-2">{inline(para.join(" ")).map((n, k) => <Fragment key={k}>{n}</Fragment>)}</p>);
  }
  return out;
}

export default function Evaluation() {
  return (
    <div className="space-y-4">
      <PageHeader title="Model evaluation report" subtitle="Every model, every metric: classification, regression, operational and the ESA score, on the ESA Kelvins data." />
      <F2Comparison />
      <article className="panel p-5 sm:p-6">{render(md)}</article>
    </div>
  );
}
