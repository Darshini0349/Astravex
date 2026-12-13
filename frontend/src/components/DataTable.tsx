import type { ReactNode } from "react";

export interface Column<T> {
  key: string;
  header: ReactNode;
  cell: (row: T) => ReactNode;
  numeric?: boolean;
  title?: string;
}

export function DataTable<T>({
  rows,
  columns,
  rowKey,
  onRowClick,
  caption,
  empty = "No rows.",
}: {
  rows: T[];
  columns: Column<T>[];
  rowKey: (row: T, i: number) => string | number;
  onRowClick?: (row: T) => void;
  caption?: string;
  empty?: string;
}) {
  if (!rows.length) return <p className="py-6 text-center text-sm text-ink-2">{empty}</p>;
  return (
    <table className="data-table w-full border-collapse text-sm">
      {caption && <caption className="sr-only">{caption}</caption>}
      <thead>
        <tr className="border-b border-line text-left text-xs text-ink-2">
          {columns.map((c) => (
            <th key={c.key} scope="col" title={c.title} className={`px-3 py-2.5 ${c.numeric ? "text-right" : ""}`}>
              {c.header}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map((r, i) => (
          <tr
            key={rowKey(r, i)}
            onClick={onRowClick ? () => onRowClick(r) : undefined}
            onKeyDown={onRowClick ? (e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), onRowClick(r)) : undefined}
            tabIndex={onRowClick ? 0 : undefined}
            className={`border-b border-line last:border-0 ${onRowClick ? "clickable cursor-pointer" : ""}`}
          >
            {columns.map((c) => (
              <td key={c.key} className={`px-3 py-2.5 align-top ${c.numeric ? "tabular text-right" : ""}`}>
                {c.cell(r)}
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
