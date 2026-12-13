import { LEVEL, type Level } from "../lib/inspector";

export function LevelBadge({ level, large = false }: { level: Level; large?: boolean }) {
  const l = LEVEL[level] ?? LEVEL["NO-MANOEUVRE"];
  return (
    <span
      className={`inline-flex shrink-0 items-center rounded-full font-semibold tracking-wide ${large ? "px-4 py-1.5 text-lg" : "px-2 py-0.5 text-[11px]"}`}
      style={{ color: l.color, background: `color-mix(in srgb, ${l.color} 16%, transparent)`, border: `1px solid color-mix(in srgb, ${l.color} 45%, transparent)` }}
    >
      {l.label}
    </span>
  );
}
