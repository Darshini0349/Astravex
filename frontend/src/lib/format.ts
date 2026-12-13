// Number formatting: true minus signs, thousands separators, log10 Pc with a fixed precision.

const MINUS = "\u2212";
const intFmt = new Intl.NumberFormat("en-US");

export const signed = (s: string) => s.replace(/^-/, MINUS);

/** True minus signs in server-written text: "straddles -6" becomes "straddles −6". */
export const minusSigns = (s: string) => s.replace(/(^|[\s([,=])-(?=\d)/g, `$1${MINUS}`);

export function fmtInt(x: number | null | undefined): string {
  return x === null || x === undefined || !Number.isFinite(x) ? "—" : signed(intFmt.format(Math.round(x)));
}

export function fmtNum(x: number | null | undefined, digits = 2): string {
  return x === null || x === undefined || !Number.isFinite(x) ? "—" : signed(x.toFixed(digits));
}

export function fmtPct(x: number | null | undefined, digits = 1): string {
  return x === null || x === undefined || !Number.isFinite(x) ? "—" : `${signed((100 * x).toFixed(digits))}%`;
}

/** log10(Pc) with two decimals; the ESA floor (-30) is shown as "floor". */
export function fmtLogPc(x: number | null | undefined): string {
  if (x === null || x === undefined || !Number.isFinite(x)) return "—";
  if (x <= -29.999) return "floor (−30)";
  return signed(x.toFixed(2));
}

export function fmtInterval(lo: number | null | undefined, hi: number | null | undefined): string {
  if (lo === null || lo === undefined || hi === null || hi === undefined) return "—";
  return `[${fmtNum(lo)}, ${fmtNum(hi)}]`;
}

/** Probability in scientific notation for very small values (e.g. 3.2 × 10⁻⁵). */
export function fmtProb(p: number | null | undefined): string {
  if (p === null || p === undefined || !Number.isFinite(p)) return "—";
  if (p === 0) return "0";
  if (p >= 0.001) return p.toPrecision(3);
  const e = Math.floor(Math.log10(p));
  const m = p / 10 ** e;
  const sup: Record<string, string> = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };
  return `${m.toFixed(1)} × 10${String(e).split("").map((c) => sup[c] ?? c).join("")}`;
}

export function fmtDays(x: number | null | undefined): string {
  return x === null || x === undefined || !Number.isFinite(x) ? "—" : `${signed(x.toFixed(2))} d`;
}

export function fmtDate(iso: string | null | undefined, withTime = true): string {
  if (!iso) return "—";
  const d = new Date(iso.endsWith("Z") || /[+-]\d\d:\d\d$/.test(iso) ? iso : `${iso}Z`);
  if (Number.isNaN(d.getTime())) return iso;
  return withTime ? `${d.toISOString().slice(0, 16).replace("T", " ")} UTC` : d.toISOString().slice(0, 10);
}

export const SOURCE_LABELS: Record<string, string> = {
  esa_train: "ESA (train file)",
  esa_test: "ESA (test file)",
  user: "Submitted",
};

export const SCORING_LABELS: Record<string, string> = {
  out_of_fold: "Held-out score: a model fitted without this event's fold",
  deployed_unseen: "Deployed model; this event was not used for training",
  deployed_in_sample: "Deployed model, which was trained on this event (in-sample, optimistic)",
  live: "Deployed model, scored on submission",
};
