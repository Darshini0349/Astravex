"""Request and response models of the REST API (Pydantic v2)."""
from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Recommendation = Literal["MANOEUVRE", "NO-MANOEUVRE", "REVIEW REQUIRED"]
ReviewDecision = Literal["MANOEUVRE", "NO-MANOEUVRE", "MONITOR"]


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# ------------------------------------------------------------------------------------------------ events


class CDMOut(ORM):
    seq: int
    time_to_tca: float = Field(description="days before TCA")
    log10_pc: float | None
    max_risk_estimate: float | None
    miss_distance_m: float | None
    relative_speed_m_s: float | None
    relative_position_r_m: float | None
    relative_position_t_m: float | None
    relative_position_n_m: float | None
    mahalanobis_distance: float | None
    chaser_object_type: str | None
    is_input: bool
    is_final: bool


class Contribution(BaseModel):
    feature: str
    value: float | None
    contribution: float
    family: str
    description: str


class ExplanationOut(ORM):
    target: str
    base_value: float
    contributions: list[Contribution]


class PredictionOut(ORM):
    id: int | None = None
    model_version: str
    scoring_mode: str
    created_at: datetime | None = None
    p_high_risk: float | None
    classifier_score: float | None
    high_risk_alarm: bool
    decision_threshold: float | None
    predicted_log10_pc: float | None
    interval_low: float | None
    interval_high: float | None
    conformal_q: float | None
    latest_input_log10_pc: float | None
    ood: bool
    ood_reasons: list[str]
    recommendation: Recommendation
    recommendation_reason: str


class ReviewIn(BaseModel):
    reviewer: str = Field(min_length=1, max_length=80)
    decision: ReviewDecision
    comment: str = Field("", max_length=2000)

    @field_validator("reviewer")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("reviewer must not be blank")
        return v


class ReviewOut(ORM):
    id: int
    event_id: int
    prediction_id: int | None
    reviewer: str
    decision: str
    comment: str
    created_at: datetime


class EventSummary(BaseModel):
    id: int
    event_key: str
    source: str
    label: str | None
    mission_id: int | None
    n_cdms: int
    n_input_cdms: int
    eligible: bool
    final_log10_pc: float | None
    high_risk: bool | None
    latest_input_log10_pc: float | None
    latest_input_time_to_tca: float | None
    chaser_object_type: str | None
    recommendation: Recommendation | None = None
    p_high_risk: float | None = None
    predicted_log10_pc: float | None = None
    interval_low: float | None = None
    interval_high: float | None = None
    ood: bool | None = None
    scoring_mode: str | None = None
    last_review_decision: str | None = None


class EventPage(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[EventSummary]


class OrbitAvailability(BaseModel):
    available: bool
    reason: str


class EventDetail(BaseModel):
    event: EventSummary
    final_time_to_tca: float | None
    tca_estimate: datetime | None
    chaser_group: int | None
    cdms: list[CDMOut]
    prediction: PredictionOut | None
    explanation: ExplanationOut | None
    reviews: list[ReviewOut]
    orbit: OrbitAvailability
    cutoff_days: float
    high_risk_threshold: float


# ------------------------------------------------------------------------------------------------ predict


class PredictRequest(BaseModel):
    cdms: list[dict[str, float | int | str | None]] = Field(
        min_length=1, description="CDMs of one event in ESA Kelvins column names; 'time_to_tca' (days) and 'risk' "
                                  "(log10 Pc) are required, missing fields are treated as unknown")
    label: str | None = Field(None, max_length=120)
    save: bool = Field(False, description="store the event, its CDMs and the prediction in the database")


class PredictResponse(BaseModel):
    model_version: str
    n_cdms: int
    n_input_cdms: int
    cutoff_days: float
    prediction: PredictionOut
    explanation: ExplanationOut
    warnings: list[str]
    event_id: int | None = None


class ColumnInfo(BaseModel):
    name: str
    unit: str
    group: str
    owner: str
    description: str
    required: bool


class PredictTemplate(BaseModel):
    cutoff_days: float
    high_risk_threshold: float
    columns: list[ColumnInfo]


class ExampleCDMs(BaseModel):
    source: str
    event_key: str
    note: str
    cdms: list[dict[str, Any]]


# ------------------------------------------------------------------------------------------------ models, stats


class ModelVersionOut(ORM):
    version: str
    kind: str
    is_active: bool
    registered_at: datetime
    description: dict


class ModelsResponse(BaseModel):
    loaded: dict | None
    load_error: str | None
    registered: list[ModelVersionOut]
    available_on_disk: list[str]


class Histogram(BaseModel):
    edges: list[float]
    counts: dict[str, list[int]]


class OutcomeCell(BaseModel):
    recommendation: str
    high_risk: bool
    count: int


class OverviewStats(BaseModel):
    n_events: int
    n_eligible: int
    n_high_risk: int
    n_scored: int
    n_reviews: int
    review_queue: int
    recommendation_counts: dict[str, int]
    scoring_modes: dict[str, int]
    model_version: str | None
    held_out: dict
    predicted_histogram: Histogram
    outcome: list[OutcomeCell]


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    database: str
    model_version: str | None
    model_error: str | None
    n_events: int | None


# ------------------------------------------------------------------------------------------------ orbital


class ConjunctionRequest(BaseModel):
    tle_a: str = Field(max_length=400, description="two-line element set, optionally with a name line")
    tle_b: str = Field(max_length=400)
    start_utc: datetime | None = Field(None, description="window start; default: the epoch of TLE A")
    duration_h: float = Field(24.0, gt=0, le=168)
    step_s: float = Field(60.0, ge=5, le=600)
    sigma_rtn_km: tuple[float, float, float] = Field((0.1, 0.3, 0.1), description="assumed 1-sigma per object")
    hard_body_radius_km: float = Field(0.01, gt=0, le=1.0)

    @field_validator("sigma_rtn_km")
    @classmethod
    def _positive(cls, v):
        if any(not (0 < s <= 100) for s in v):
            raise ValueError("sigmas must be in (0, 100] km")
        return v


class ApproachOut(BaseModel):
    tca_utc: str
    miss_distance_km: float
    relative_speed_km_s: float
    miss_rtn_km: list[float]
    pc_assumed_covariance: float | None
    pc_max_isotropic: float
    tle_age_days: float | None = None
    low_confidence: bool = False
    ai_risk: float | None = None
    ai_reasons: list[str] = []
    at_window_edge: bool
    ecef_a_km: list[float] = Field(description="object A at TCA, Earth-fixed (pseudo-ECEF), km")
    ecef_b_km: list[float]
    teme_a: dict[str, list[float]] | None = Field(None, description="object A at TCA in TEME: r_km, v_km_s")
    teme_b: dict[str, list[float]] | None = None


class TrackOut(BaseModel):
    ecef_km: list[list[float]]
    lat_deg: list[float]
    lon_deg: list[float]
    alt_km: list[float]


class ConjunctionResponse(BaseModel):
    objects: list[dict[str, Any]]
    window: dict[str, Any]
    approaches: list[ApproachOut]
    tracks: dict[str, Any]
    assumptions: dict[str, Any]
    warnings: list[str]
    disclaimer: str


class ExampleTLEs(BaseModel):
    tle_a: str
    tle_b: str
    start_utc: datetime
    duration_h: float
    note: str


class LiveTLEOut(BaseModel):
    norad_id: int
    name: str
    tle: str = Field(description="name line + two element lines, ready for /orbital/conjunction")
    epoch_utc: datetime
    fetched_utc: datetime
    source: str = "CelesTrak GP"


class OrbitSummary(BaseModel):
    regime: str = Field(description="LEO, MEO, GEO, HEO or Beyond GEO")
    perigee_km: float
    apogee_km: float
    period_min: float
    inclination_deg: float
    eccentricity: float


class LiveConjunctionOut(BaseModel):
    norad_id_1: int
    name_1: str
    norad_id_2: int
    name_2: str
    tca_utc: datetime
    min_range_km: float
    relative_speed_km_s: float
    max_prob: float
    orbit_1: OrbitSummary | None = Field(None, description="from the CelesTrak SATCAT catalogue")
    orbit_2: OrbitSummary | None = None
    tle_age_days_1: float | None = Field(None, description="age of object 1's elements in the live catalogue")
    tle_age_days_2: float | None = None
    low_confidence: bool = Field(False, description="an object's elements are over 7 days old or not in the catalogue")
    pc_estimate: float | None = Field(None, description="Pc from the miss distance with the assumed covariance")
    ai_risk: float | None = Field(None, description="bridge model: P(high risk), trained on ESA history")
    ai_reasons: list[str] = []


class ReportBucket(BaseModel):
    recommendation: str
    count: int
    items: list[LiveConjunctionOut]
    pc_estimates: list[float]


class LiveReportOut(BaseModel):
    source: str = "CelesTrak SOCRATES (every approach within 5 km in the next 7 days)"
    fetched_utc: datetime
    hours: float
    catalog_fetched_utc: datetime | None = None
    ai_model: str | None = None
    total: int
    buckets: list[ReportBucket]
    note: str


class LiveConjunctionsOut(BaseModel):
    source: str = "CelesTrak SOCRATES (sorted by maximum probability)"
    fetched_utc: datetime
    note: str
    items: list[LiveConjunctionOut]


class LiveSatellitesOut(BaseModel):
    source: str = "CelesTrak GP (group: active)"
    full_catalogue: bool = Field(False, description="every tracked object (Space-Track), not only active satellites")
    hint: str | None = Field(None, description="why the full catalogue is not in use")
    catalog: str = Field(description="catalogue version; /orbital/live/positions sends the same id (X-SW5-Catalog)")
    fetched_utc: datetime
    count: int
    norad_ids: list[int]
    names: list[str]
    regimes: list[str]
    kinds: list[str] = Field(description="active, inactive, rocket, debris or unknown, per object")
    note: str


class SatelliteState(BaseModel):
    time_utc: datetime
    lat_deg: float
    lon_deg: float
    alt_km: float
    speed_km_s: float = Field(description="inertial speed")
    sunlit: bool = Field(description="outside Earth's shadow (cylindrical shadow model)")


class SatelliteTrack(BaseModel):
    start_utc: datetime
    step_s: float
    ecef_km: list[tuple[float, float, float]]
    lat_deg: list[float]
    lon_deg: list[float]
    alt_km: list[float]
    speed_km_s: list[float]
    sunlit: list[bool]
    shadow_km: list[float]  # signed distance from the edge of Earth's shadow: positive in sunlight


class LiveSatelliteOut(BaseModel):
    norad_id: int
    name: str
    in_catalog: bool = Field(description="in the live sky's catalogue, i.e. a dot on the globe")
    intl_designator: str | None = None
    object_type: str | None = None
    ops_status: str | None = None
    owner: str | None = Field(None, description="CelesTrak SATCAT owner code, e.g. US, PRC, CIS, ESA, ISS")
    launch_date: date | None = None
    launch_site: str | None = None
    orbit: OrbitSummary
    revs_per_day: float
    tle: str = Field(description="name line + two element lines, ready for /orbital/conjunction")
    epoch_utc: datetime
    fetched_utc: datetime
    state: SatelliteState
    track: SatelliteTrack = Field(description="the next orbit (at most a day), Earth-fixed")
    source: str = "CelesTrak GP and SATCAT; positions from this project's SGP4 engine"


class ScreenObject(BaseModel):
    norad_id: int
    name: str
    epoch_utc: datetime
    orbit: OrbitSummary


class ScreenApproach(BaseModel):
    norad_id: int
    name: str
    orbit: OrbitSummary | None = None
    tca_utc: datetime
    miss_distance_km: float
    relative_speed_km_s: float
    miss_rtn_km: tuple[float, float, float] = Field(description="other object minus this one, in this one's RTN frame")
    pc_assumed_covariance: float | None
    pc_max_isotropic: float
    tle_age_days: float | None = Field(None, description="age of the other object's elements, days")
    low_confidence: bool = Field(False, description="either object's elements are older than 7 days or missing")
    ai_risk: float | None = Field(None, description="bridge model: calibrated P(high risk), ESA-trained on live features")
    ai_reasons: list[str] = []


class FlyingTogether(BaseModel):
    norad_id: int
    name: str
    min_distance_km: float


class LiveScreenOut(BaseModel):
    source: str = "this project's SGP4 screen against CelesTrak's active satellites"
    primary: ScreenObject
    start_utc: datetime
    duration_h: float
    step_s: float
    catalogue_size: int
    candidates: int = Field(description="satellites whose perigee-apogee band overlaps this one's")
    report_km: float
    found: int = Field(description="approaches within report_km; the list holds them closest first")
    complete: bool = Field(description="false when there were more encounters than the screen refines: found is a floor")
    approaches: list[ScreenApproach]
    catalog_fetched_utc: datetime | None = None
    ai_model: str | None = None
    flying_together: list[FlyingTogether] = Field(description="docked or in formation: they move together")
    assumptions: dict[str, Any]
    note: str
    disclaimer: str
