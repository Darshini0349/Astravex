// Typed client for the SW-5 REST API (backend/app/schemas.py). All calls are relative to /api, which the Vite dev
// server and nginx proxy to the FastAPI backend.

export type Recommendation = "MANOEUVRE" | "NO-MANOEUVRE" | "REVIEW REQUIRED";
export type ReviewDecision = "MANOEUVRE" | "NO-MANOEUVRE" | "MONITOR";
export const RECOMMENDATIONS: Recommendation[] = ["MANOEUVRE", "REVIEW REQUIRED", "NO-MANOEUVRE"];

export interface Health {
  status: "ok" | "degraded";
  database: string;
  model_version: string | null;
  model_error: string | null;
  n_events: number | null;
}

export interface HeldOut {
  [metric: string]: number;
}

export interface OverviewStats {
  n_events: number;
  n_eligible: number;
  n_high_risk: number;
  n_scored: number;
  n_reviews: number;
  review_queue: number;
  recommendation_counts: Record<Recommendation, number>;
  scoring_modes: Record<string, number>;
  model_version: string | null;
  held_out: Record<string, HeldOut>;
  predicted_histogram: { edges: number[]; counts: Record<Recommendation, number[]> };
  outcome: { recommendation: Recommendation; high_risk: boolean; count: number }[];
}

export interface EventSummary {
  id: number;
  event_key: string;
  source: string;
  label: string | null;
  mission_id: number | null;
  n_cdms: number;
  n_input_cdms: number;
  eligible: boolean;
  final_log10_pc: number | null;
  high_risk: boolean | null;
  latest_input_log10_pc: number | null;
  latest_input_time_to_tca: number | null;
  chaser_object_type: string | null;
  recommendation: Recommendation | null;
  p_high_risk: number | null;
  predicted_log10_pc: number | null;
  interval_low: number | null;
  interval_high: number | null;
  ood: boolean | null;
  scoring_mode: string | null;
  last_review_decision: string | null;
}

export interface EventPage {
  total: number;
  limit: number;
  offset: number;
  items: EventSummary[];
}

export interface CDM {
  seq: number;
  time_to_tca: number;
  log10_pc: number | null;
  max_risk_estimate: number | null;
  miss_distance_m: number | null;
  relative_speed_m_s: number | null;
  relative_position_r_m: number | null;
  relative_position_t_m: number | null;
  relative_position_n_m: number | null;
  mahalanobis_distance: number | null;
  chaser_object_type: string | null;
  is_input: boolean;
  is_final: boolean;
}

export interface Contribution {
  feature: string;
  value: number | null;
  contribution: number;
  family: string;
  description: string;
}

export interface Explanation {
  target: string;
  base_value: number;
  contributions: Contribution[];
}

export interface Prediction {
  id: number | null;
  model_version: string;
  scoring_mode: string;
  created_at: string | null;
  p_high_risk: number | null;
  classifier_score: number | null;
  high_risk_alarm: boolean;
  decision_threshold: number | null;
  predicted_log10_pc: number | null;
  interval_low: number | null;
  interval_high: number | null;
  conformal_q: number | null;
  latest_input_log10_pc: number | null;
  ood: boolean;
  ood_reasons: string[];
  recommendation: Recommendation;
  recommendation_reason: string;
}

export interface Review {
  id: number;
  event_id: number;
  prediction_id: number | null;
  reviewer: string;
  decision: ReviewDecision;
  comment: string;
  created_at: string;
}

export interface EventDetail {
  event: EventSummary;
  final_time_to_tca: number | null;
  tca_estimate: string | null;
  chaser_group: number | null;
  cdms: CDM[];
  prediction: Prediction | null;
  explanation: Explanation | null;
  reviews: Review[];
  orbit: { available: boolean; reason: string };
  cutoff_days: number;
  high_risk_threshold: number;
}

export type CDMRecord = Record<string, number | string | null>;

export interface PredictResponse {
  model_version: string;
  n_cdms: number;
  n_input_cdms: number;
  cutoff_days: number;
  prediction: Prediction;
  explanation: Explanation;
  warnings: string[];
  event_id: number | null;
}

export interface ColumnInfo {
  name: string;
  unit: string;
  group: string;
  owner: string;
  description: string;
  required: boolean;
}

export interface PredictTemplate {
  cutoff_days: number;
  high_risk_threshold: number;
  columns: ColumnInfo[];
}

export interface ExampleCDMs {
  source: string;
  event_key: string;
  note: string;
  cdms: CDMRecord[];
}

export interface ModelVersionInfo {
  version: string;
  kind: string;
  is_active: boolean;
  registered_at: string;
  description: Record<string, unknown>;
}

export interface PackageDescription {
  version: string;
  n_features: number;
  classifier: { model: string; threshold: number; calibration: string };
  regressor: {
    alpha: number;
    target: string;
    clip?: number;
    min_bin_size?: number;
    conformal_q_global: number | null;
    mondrian_edges: number[];
    conformal_q_by_bin: Record<string, number> | null;
    calibration_events_by_bin: Record<string, number> | null;
    calibration_bin_groups?: number[][] | null;
    oof_coverage: number | null;
  };
  policy: { manoeuvre_threshold_log10: number; escalate_on_ood: boolean; escalate_on_classifier_alarm: boolean };
  ood: { features: string[]; quantiles: number[] };
  created_at_utc?: string;
  n_training_events?: number;
  n_training_high_risk?: number;
  evaluation_held_out?: Record<string, HeldOut>;
  code_commit?: string | null;
  training_data?: Record<string, unknown>;
}

export interface ModelsResponse {
  loaded: PackageDescription | null;
  load_error: string | null;
  registered: ModelVersionInfo[];
  available_on_disk: string[];
}

export type Row = Record<string, string | number | boolean | null>;

export interface ReportTables {
  phases: {
    phase3?: { metrics?: Row[]; paired?: Row[] };
    phase4?: { metrics?: Row[]; paired?: Row[] };
    phase5?: { metrics?: Row[]; policy?: Row[]; importance?: Row[] };
  };
}

export interface Approach {
  tca_utc: string;
  miss_distance_km: number;
  relative_speed_km_s: number;
  miss_rtn_km: number[];
  pc_assumed_covariance: number | null;
  pc_max_isotropic: number;
  at_window_edge: boolean;
  ecef_a_km: number[];
  ecef_b_km: number[];
  teme_a?: { r_km: number[]; v_km_s: number[] } | null;
  teme_b?: { r_km: number[]; v_km_s: number[] } | null;
}

export interface Track {
  ecef_km: number[][];
  lat_deg: number[];
  lon_deg: number[];
  alt_km: number[];
}

export interface ConjunctionResponse {
  objects: { norad_id: number; name: string; epoch_utc: string; orbit?: OrbitSummary | null }[];
  window: { start_utc: string; duration_h: number; step_s: number };
  approaches: Approach[];
  tracks: { times_utc: string[]; objects: Track[] };
  assumptions: { sigma_rtn_km: number[]; hard_body_radius_km: number; frame: string };
  warnings: string[];
  disclaimer: string;
}

export interface ConjunctionRequest {
  tle_a: string;
  tle_b: string;
  start_utc?: string | null;
  duration_h: number;
  step_s: number;
  sigma_rtn_km: [number, number, number];
  hard_body_radius_km: number;
}

export interface ExampleTLEs {
  tle_a: string;
  tle_b: string;
  start_utc: string;
  duration_h: number;
  note: string;
}

export interface OrbitSummary {
  regime: "LEO" | "MEO" | "GEO" | "HEO" | "Beyond GEO" | string;
  perigee_km: number;
  apogee_km: number;
  period_min: number;
  inclination_deg: number;
  eccentricity: number;
}

export interface LiveTLE {
  norad_id: number;
  name: string;
  tle: string;
  epoch_utc: string;
  fetched_utc: string;
  source: string;
}

export interface LiveConjunction {
  norad_id_1: number;
  name_1: string;
  norad_id_2: number;
  name_2: string;
  tca_utc: string;
  min_range_km: number;
  relative_speed_km_s: number;
  max_prob: number;
  orbit_1?: OrbitSummary | null;
  orbit_2?: OrbitSummary | null;
  tle_age_days_1?: number | null;
  tle_age_days_2?: number | null;
  low_confidence?: boolean;
  pc_estimate?: number | null;
  ai_risk?: number | null;
  ai_reasons?: string[];
}

export interface LiveReport {
  source: string;
  fetched_utc: string;
  hours: number;
  catalog_fetched_utc: string | null;
  ai_model: string | null;
  total: number;
  note: string;
  buckets: { recommendation: Recommendation; count: number; items: LiveConjunction[]; pc_estimates: number[] }[];
}

export interface AlertItem {
  id: number;
  norad_id_1: number;
  name_1: string;
  norad_id_2: number;
  name_2: string;
  tca_utc: string;
  miss_distance_km: number;
  relative_speed_km_s: number;
  pc: number;
  ai_risk: number | null;
  recommendation: Recommendation;
  is_test: boolean;
  read: boolean;
  telegram_sent: boolean;
  created_at: string;
  link: string;
}

export interface Alerts {
  unread: number;
  total: number;
  telegram: boolean;
  items: AlertItem[];
}

export interface BridgeMetrics { f2: number; recall: number; precision: number; alarms: number; caught: number; missed: number; pr_auc?: number; brier?: number; threshold_log10_pc?: number }
export interface BridgeSummary {
  version: string;
  trained_utc: string;
  features: string[];
  threshold: number;
  events: number;
  high_risk: number;
  cv: string;
  bridge_oof: BridgeMetrics;
  "physics_rule_pc_ge_1e-6": BridgeMetrics;
  physics_rule_tuned: BridgeMetrics;
  wins_on_f2: boolean;
  wins_on_recall: boolean;
}

export interface LiveConjunctions {
  source: string;
  fetched_utc: string;
  note: string;
  items: LiveConjunction[];
}

/** Every active satellite of the CelesTrak catalogue, in the order the positions feed uses. */
export interface LiveSatellites {
  full_catalogue: boolean; // every tracked object (Space-Track), or only CelesTrak's active satellites
  hint: string | null; // why the full catalogue is not in use
  kinds: string[]; // active, inactive, rocket, debris or unknown, per object
  source: string;
  catalog: string;
  fetched_utc: string;
  count: number;
  norad_ids: number[];
  names: string[];
  regimes: string[];
  note: string;
}

/** Earth-fixed positions of the catalogue on a time grid: data[(step * count + satellite) * 3 + axis], km. */
export interface PositionWindow {
  catalog: string;
  startMs: number;
  stepMs: number;
  steps: number;
  count: number;
  data: Float32Array;
}

export interface SatelliteState {
  time_utc: string;
  lat_deg: number;
  lon_deg: number;
  alt_km: number;
  speed_km_s: number;
  sunlit: boolean;
}

export interface SatelliteTrack {
  start_utc: string;
  step_s: number;
  ecef_km: [number, number, number][];
  lat_deg: number[];
  lon_deg: number[];
  alt_km: number[];
  speed_km_s: number[];
  sunlit: boolean[];
  shadow_km: number[]; // signed distance from the edge of Earth's shadow: positive in sunlight
}

export interface LiveSatellite {
  norad_id: number;
  name: string;
  in_catalog: boolean;
  intl_designator: string | null;
  object_type: string | null;
  ops_status: string | null;
  owner: string | null;
  launch_date: string | null;
  launch_site: string | null;
  orbit: OrbitSummary;
  revs_per_day: number;
  tle: string;
  epoch_utc: string;
  fetched_utc: string;
  state: SatelliteState;
  track: SatelliteTrack;
  source: string;
}

export interface ScreenApproach {
  norad_id: number;
  name: string;
  orbit: OrbitSummary | null;
  tca_utc: string;
  miss_distance_km: number;
  relative_speed_km_s: number;
  miss_rtn_km: [number, number, number];
  pc_assumed_covariance: number | null;
  pc_max_isotropic: number;
  tle_age_days?: number | null;
  low_confidence?: boolean;
  ai_risk?: number | null;
  ai_reasons?: string[];
}

export interface LiveScreen {
  source: string;
  primary: { norad_id: number; name: string; epoch_utc: string; orbit: OrbitSummary };
  start_utc: string;
  duration_h: number;
  step_s: number;
  catalogue_size: number;
  candidates: number;
  report_km: number;
  found: number; // all approaches within report_km; "approaches" lists them closest first
  complete: boolean; // false: more encounters than the screen refines, so "found" is a floor
  approaches: ScreenApproach[];
  catalog_fetched_utc?: string | null;
  ai_model?: string | null;
  flying_together: { norad_id: number; name: string; min_distance_km: number }[];
  note: string;
  disclaimer: string;
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

const API_KEY_STORAGE = "sw5-api-key";
export const apiKey = {
  get: () => sessionStorage.getItem(API_KEY_STORAGE) ?? "",
  set: (v: string) => (v ? sessionStorage.setItem(API_KEY_STORAGE, v) : sessionStorage.removeItem(API_KEY_STORAGE)),
};

function detailMessage(body: unknown, status: number): string {
  const detail = (body as { detail?: unknown })?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((d: { loc?: unknown[]; msg?: string }) => `${(d.loc ?? []).slice(1).join(".") || "request"}: ${d.msg ?? "invalid"}`)
      .join("; ");
  }
  return `request failed (HTTP ${status})`;
}

async function request<T>(path: string, init?: RequestInit & { json?: unknown }): Promise<T> {
  const headers: Record<string, string> = { Accept: "application/json" };
  let body = init?.body;
  if (init?.json !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(init.json);
  }
  const key = apiKey.get();
  if (key && (init?.method === "POST" || init?.method === "DELETE")) headers["X-API-Key"] = key;
  const res = await fetch(`/api${path}`, { ...init, headers: { ...headers, ...(init?.headers as object) }, body });
  const text = await res.text();
  let parsed: unknown = null;
  try {
    parsed = text ? JSON.parse(text) : null;
  } catch {
    parsed = null;
  }
  if (!res.ok) throw new ApiError(res.status, detailMessage(parsed, res.status));
  return parsed as T;
}

/** The binary positions feed (float32), with its grid in the response headers. */
async function positions(startUtc: string, stepS: number, steps: number): Promise<PositionWindow> {
  const res = await fetch(`/api/orbital/live/positions${qs({ start_utc: startUtc, step_s: stepS, steps })}`);
  if (!res.ok) {
    let parsed: unknown = null;
    try {
      parsed = JSON.parse(await res.text());
    } catch {
      parsed = null;
    }
    throw new ApiError(res.status, detailMessage(parsed, res.status));
  }
  const h = res.headers;
  return {
    catalog: h.get("X-SW5-Catalog") ?? "",
    startMs: Date.parse(h.get("X-SW5-Start-Utc") ?? ""),
    stepMs: Number(h.get("X-SW5-Step-S")) * 1000,
    steps: Number(h.get("X-SW5-Steps")),
    count: Number(h.get("X-SW5-Count")),
    data: new Float32Array(await res.arrayBuffer()),
  };
}

const qs = (params: Record<string, string | number | boolean | null | undefined>) => {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== null && v !== "") p.set(k, String(v));
  const s = p.toString();
  return s ? `?${s}` : "";
};

export const api = {
  health: () => request<Health>("/health"),
  overview: () => request<OverviewStats>("/stats/overview"),
  events: (params: Record<string, string | number | boolean | null | undefined>) => request<EventPage>(`/events${qs(params)}`),
  event: (id: number) => request<EventDetail>(`/events/${id}`),
  review: (id: number, body: { reviewer: string; decision: ReviewDecision; comment: string }) =>
    request<Review>(`/events/${id}/reviews`, { method: "POST", json: body }),
  template: () => request<PredictTemplate>("/predict/template"),
  example: (eventKey?: number) => request<ExampleCDMs>(`/predict/example${qs({ event_key: eventKey })}`),
  predict: (body: { cdms: CDMRecord[]; label?: string | null; save: boolean }) =>
    request<PredictResponse>("/predict", { method: "POST", json: body }),
  models: () => request<ModelsResponse>("/models"),
  reports: () => request<ReportTables>("/reports/metrics"),
  orbitalExample: () => request<ExampleTLEs>("/orbital/example"),
  conjunction: (body: ConjunctionRequest) => request<ConjunctionResponse>("/orbital/conjunction", { method: "POST", json: body }),
  liveTle: (noradId: number) => request<LiveTLE>(`/orbital/live/tle${qs({ norad_id: noradId })}`),
  liveConjunctions: (limit = 20, noradId?: number) =>
    request<LiveConjunctions>(`/orbital/live/conjunctions${qs({ limit, norad_id: noradId })}`),
  liveReport: (perBucket = 50, hours = 48) => request<LiveReport>(`/orbital/live/report${qs({ per_bucket: perBucket, hours })}`),
  bridge: () => request<BridgeSummary>("/orbital/bridge"),
  alerts: (limit = 50) => request<Alerts>(`/alerts${qs({ limit })}`),
  markAlertsRead: () => request<{ ok: boolean }>("/alerts/read", { method: "POST" }),
  testAlert: () => request<AlertItem>("/alerts/test", { method: "POST" }),
  liveSatellites: () => request<LiveSatellites>("/orbital/live/satellites"),
  liveSatellite: (noradId: number, at?: string) => request<LiveSatellite>(`/orbital/live/satellites/${noradId}${qs({ at })}`),
  liveScreen: (noradId: number, hours = 48) => request<LiveScreen>(`/orbital/live/screen${qs({ norad_id: noradId, hours })}`),
  livePositions: positions,
};
export { request as apiRequest };
