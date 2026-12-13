// Orbit regime badge and an altitude chart showing where two objects orbit (LEO / MEO / GEO / HEO).
import type { OrbitSummary } from "../api";
import { fmtNum } from "../lib/format";

/** CSS colour variable of each regime (the live globe reads them with cssVar). */
export const REGIME_VAR: Record<string, string> = {
  LEO: "--series-1",
  MEO: "--series-3",
  GEO: "--series-7",
  HEO: "--series-2",
  "Beyond GEO": "--series-5",
};
export const REGIMES = Object.keys(REGIME_VAR);
export const REGIME_COLOUR: Record<string, string> = Object.fromEntries(REGIMES.map((r) => [r, `var(${REGIME_VAR[r]})`]));

export const REGIME_HELP: Record<string, string> = {
  LEO: "Low Earth orbit: the whole orbit is below 2,000 km",
  MEO: "Medium Earth orbit: between 2,000 km and the geostationary belt (navigation satellites)",
  GEO: "Geostationary / geosynchronous: about 35,786 km, one orbit per day",
  HEO: "Highly elliptical orbit: eccentricity 0.25 or more (e.g. Molniya, transfer orbits)",
  "Beyond GEO": "Entirely above the geostationary belt",
};

export const fmtAlt = (km: number) => `${fmtNum(km, 0)} km`;

export function orbitLine(o: OrbitSummary): string {
  const size = Math.abs(o.apogee_km - o.perigee_km) < 5 ? fmtAlt(o.perigee_km) : `${fmtNum(o.perigee_km, 0)} × ${fmtAlt(o.apogee_km)}`;
  return `${size} · ${fmtNum(o.period_min, 1)} min · ${fmtNum(o.inclination_deg, 1)}°`;
}

export function RegimeBadge({ orbit, size = "sm" }: { orbit: OrbitSummary | null | undefined; size?: "sm" | "md" }) {
  if (!orbit) return null;
  const c = REGIME_COLOUR[orbit.regime] ?? "var(--ink-2)";
  return (
    <span
      className={`inline-flex shrink-0 items-center rounded-full font-semibold tracking-wide ${size === "md" ? "px-2.5 py-0.5 text-xs" : "px-1.5 py-px text-[0.65rem]"}`}
      style={{ color: c, background: `color-mix(in srgb, ${c} 16%, transparent)`, boxShadow: `inset 0 0 0 1px color-mix(in srgb, ${c} 45%, transparent)` }}
      title={`${REGIME_HELP[orbit.regime] ?? orbit.regime}. Perigee ${fmtAlt(orbit.perigee_km)}, apogee ${fmtAlt(orbit.apogee_km)}, period ${fmtNum(orbit.period_min, 1)} min, inclination ${fmtNum(orbit.inclination_deg, 1)}°.`}
    >
      {orbit.regime}
    </span>
  );
}

// log altitude axis: 100 km .. 100,000 km
const LO = Math.log10(100), HI = Math.log10(100000);
const xOf = (km: number, w: number) => ((Math.log10(Math.min(Math.max(km, 100), 100000)) - LO) / (HI - LO)) * w;

/** Where the objects orbit: regime zones on a log altitude axis, each object as a bar from perigee to apogee. */
export function OrbitBands({ objects, colours, encounterAltKm }: {
  objects: { name: string; orbit?: OrbitSummary | null }[];
  colours: string[];
  encounterAltKm?: number | null;
}) {
  const rows = objects.filter((o) => o.orbit);
  if (!rows.length) return null;
  const W = 1000, rowH = 34, top = 30, H = top + rows.length * rowH + 34;
  const zones = [
    { label: "LEO", from: 100, to: 2000, colour: REGIME_COLOUR.LEO },
    { label: "MEO", from: 2000, to: 35286, colour: REGIME_COLOUR.MEO },
    { label: "GEO", from: 35286, to: 36286, colour: REGIME_COLOUR.GEO },
    { label: "", from: 36286, to: 100000, colour: "var(--ink-2)" },
  ];
  const ticks = [200, 500, 1000, 2000, 5000, 10000, 20000, 35786, 100000];
  return (
    <section className="panel p-5 sm:p-6">
      <h2 className="text-base font-semibold">Where they orbit</h2>
      <p className="mt-0.5 text-sm text-ink-2">
        Orbit regime of each object from today's elements: each bar runs from the lowest (perigee) to the highest (apogee) altitude; logarithmic altitude axis.
      </p>
      <div className="mt-3 flex flex-wrap gap-x-6 gap-y-2">
        {objects.map((o, i) =>
          o.orbit ? (
            <span key={i} className="flex items-center gap-2 text-sm">
              <span className="inline-block h-1 w-5 rounded" style={{ background: colours[i] }} aria-hidden="true" />
              <span className="font-medium">{o.name}</span>
              <RegimeBadge orbit={o.orbit} size="md" />
              <span className="tabular text-xs text-ink-2">{orbitLine(o.orbit)}</span>
            </span>
          ) : null,
        )}
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="mt-3 w-full" role="img" aria-label={`Altitude ranges: ${rows.map((o) => `${o.name} ${o.orbit!.regime} ${fmtAlt(o.orbit!.perigee_km)} to ${fmtAlt(o.orbit!.apogee_km)}`).join("; ")}`}>
        {zones.map((z) => (
          <g key={z.from}>
            <rect x={xOf(z.from, W)} y={top - 6} width={xOf(z.to, W) - xOf(z.from, W)} height={rows.length * rowH + 6} fill={z.colour} opacity={z.label ? 0.1 : 0.04} />
            {z.label && (
              <text x={(xOf(z.from, W) + xOf(z.to, W)) / 2} y={top - 12} textAnchor="middle" fontSize="12" fontWeight="700" fill={z.colour} letterSpacing="1.5">
                {z.label}
              </text>
            )}
          </g>
        ))}
        {rows.map((o, i) => {
          const y = top + i * rowH + rowH / 2;
          const p = xOf(o.orbit!.perigee_km, W), q = xOf(o.orbit!.apogee_km, W);
          const mid = (p + q) / 2, half = Math.max((q - p) / 2, 9); // near-circular orbits still get a visible bar
          const x1 = mid - half, x2 = mid + half;
          const c = colours[objects.indexOf(o)];
          const labelLeft = x2 > W * 0.72;
          return (
            <g key={i}>
              <line x1={x1} x2={x2} y1={y} y2={y} stroke={c} strokeWidth="10" strokeLinecap="round">
                <title>{`${o.name}: ${fmtAlt(o.orbit!.perigee_km)} to ${fmtAlt(o.orbit!.apogee_km)}`}</title>
              </line>
              <line x1={x1} x2={x2} y1={y} y2={y} stroke={c} strokeWidth="22" strokeLinecap="round" opacity="0.18" />
              <text x={labelLeft ? x1 - 12 : x2 + 12} y={y + 4} textAnchor={labelLeft ? "end" : "start"} fontSize="12" fontWeight="600" fill="var(--ink)">
                {o.name}
              </text>
            </g>
          );
        })}
        {encounterAltKm != null && encounterAltKm > 100 && (
          <g>
            <line x1={xOf(encounterAltKm, W)} x2={xOf(encounterAltKm, W)} y1={top - 6} y2={top + rows.length * rowH} stroke="var(--status-warning)" strokeWidth="1.5" strokeDasharray="4 3" />
            <text x={xOf(encounterAltKm, W) + 5} y={top + rows.length * rowH - 4} fontSize="11" fontWeight="600" fill="var(--status-warning)" stroke="var(--page)" strokeWidth="3.5" paintOrder="stroke">
              closest approach {fmtAlt(encounterAltKm)}
            </text>
          </g>
        )}
        {ticks.map((t) => (
          <g key={t}>
            <line x1={xOf(t, W)} x2={xOf(t, W)} y1={top + rows.length * rowH} y2={top + rows.length * rowH + 5} stroke="var(--axis)" />
            <text x={Math.min(Math.max(xOf(t, W), 18), W - 30)} y={top + rows.length * rowH + 19} textAnchor="middle" fontSize="11" fill="var(--ink-2)">
              {t >= 1000 ? `${fmtNum(t / 1000, t === 35786 ? 1 : 0)}k` : t}
            </text>
          </g>
        ))}
        <text x={W} y={H - 1} textAnchor="end" fontSize="11" fill="var(--ink-2)">altitude, km</text>
      </svg>
    </section>
  );
}
