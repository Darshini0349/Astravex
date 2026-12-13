"""Relational schema (8 tables): events, cdms, model_versions, predictions, explanations, reviews, alerts, watchlist.

* ``events``         one conjunction event (an ESA Kelvins event, or one submitted through ``POST /api/predict``)
* ``cdms``           the CDM history of an event (key columns only; the full 103-column CDMs stay in parquet)
* ``model_versions`` model packages that produced predictions (deployed package, out-of-fold evaluation packages)
* ``predictions``    model output per event and version; ``is_current`` marks the one the dashboard shows
* ``explanations``   TreeSHAP contributions behind a prediction
* ``reviews``        human decisions on events, the "REVIEW REQUIRED" queue's outcome

ESA ground truth (``final_log10_pc``, ``high_risk``) is stored for evaluation displays only; it is never a model input.
"""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Event(Base):
    __tablename__ = "events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    event_key: Mapped[str] = mapped_column(String(64), unique=True)  # "esa:<raw event id>" or "user:<uuid>"
    source: Mapped[str] = mapped_column(String(16), index=True)  # esa_train | esa_test | user
    label: Mapped[str | None] = mapped_column(String(120))
    source_event_id: Mapped[int | None] = mapped_column(Integer)
    mission_id: Mapped[int | None] = mapped_column(Integer, index=True)
    chaser_group: Mapped[int | None] = mapped_column(Integer)
    n_cdms: Mapped[int] = mapped_column(Integer, default=0)
    n_input_cdms: Mapped[int] = mapped_column(Integer, default=0)
    eligible: Mapped[bool] = mapped_column(Boolean, default=False)  # valid label + >= 1 input CDM (ESA protocol)
    final_time_to_tca: Mapped[float | None] = mapped_column(Float)
    final_log10_pc: Mapped[float | None] = mapped_column(Float)  # observed risk of the final CDM (ground truth)
    high_risk: Mapped[bool | None] = mapped_column(Boolean, index=True)  # final >= -6, eligible events only
    latest_input_log10_pc: Mapped[float | None] = mapped_column(Float)
    latest_input_time_to_tca: Mapped[float | None] = mapped_column(Float)
    chaser_object_type: Mapped[str | None] = mapped_column(String(16))
    tca_estimate: Mapped[datetime | None] = mapped_column(DateTime)  # inferred from space weather; approximate
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    cdms: Mapped[list[CDM]] = relationship(back_populates="event", order_by="CDM.seq", cascade="all, delete-orphan",
                                           passive_deletes=True)
    predictions: Mapped[list[Prediction]] = relationship(back_populates="event", cascade="all, delete-orphan",
                                                         passive_deletes=True)
    reviews: Mapped[list[Review]] = relationship(back_populates="event", order_by="Review.created_at",
                                                 cascade="all, delete-orphan", passive_deletes=True)


class CDM(Base):
    __tablename__ = "cdms"
    __table_args__ = (UniqueConstraint("event_id", "seq", name="uq_cdms_event_seq"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("events.id", ondelete="CASCADE"), index=True)
    seq: Mapped[int] = mapped_column(Integer)  # order of issue within the event
    time_to_tca: Mapped[float] = mapped_column(Float)  # days
    log10_pc: Mapped[float | None] = mapped_column(Float)
    max_risk_estimate: Mapped[float | None] = mapped_column(Float)
    miss_distance_m: Mapped[float | None] = mapped_column(Float)
    relative_speed_m_s: Mapped[float | None] = mapped_column(Float)
    relative_position_r_m: Mapped[float | None] = mapped_column(Float)
    relative_position_t_m: Mapped[float | None] = mapped_column(Float)
    relative_position_n_m: Mapped[float | None] = mapped_column(Float)
    mahalanobis_distance: Mapped[float | None] = mapped_column(Float)
    chaser_object_type: Mapped[str | None] = mapped_column(String(16))
    is_input: Mapped[bool] = mapped_column(Boolean, default=False)  # issued >= cutoff before TCA, not the final CDM
    is_final: Mapped[bool] = mapped_column(Boolean, default=False)

    event: Mapped[Event] = relationship(back_populates="cdms")


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    version: Mapped[str] = mapped_column(String(120), unique=True)
    kind: Mapped[str] = mapped_column(String(16))  # deployed | out_of_fold
    is_active: Mapped[bool] = mapped_column(Boolean, default=False)
    description: Mapped[dict] = mapped_column(JSON, default=dict)
    registered_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Prediction(Base):
    __tablename__ = "predictions"
    __table_args__ = (Index("ix_predictions_current_rec", "is_current", "recommendation"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("events.id", ondelete="CASCADE"), index=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id", ondelete="CASCADE"), index=True)
    # out_of_fold (scored by a package that never saw the event) | deployed_unseen | deployed_in_sample | live
    scoring_mode: Mapped[str] = mapped_column(String(24))
    is_current: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    p_high_risk: Mapped[float | None] = mapped_column(Float)
    classifier_score: Mapped[float | None] = mapped_column(Float)
    high_risk_alarm: Mapped[bool] = mapped_column(Boolean)
    decision_threshold: Mapped[float | None] = mapped_column(Float)
    predicted_log10_pc: Mapped[float | None] = mapped_column(Float)
    interval_low: Mapped[float | None] = mapped_column(Float)
    interval_high: Mapped[float | None] = mapped_column(Float)
    conformal_q: Mapped[float | None] = mapped_column(Float)
    latest_input_log10_pc: Mapped[float | None] = mapped_column(Float)
    ood: Mapped[bool] = mapped_column(Boolean, default=False)
    ood_reasons: Mapped[list] = mapped_column(JSON, default=list)
    recommendation: Mapped[str] = mapped_column(String(24))
    recommendation_reason: Mapped[str] = mapped_column(Text, default="")

    event: Mapped[Event] = relationship(back_populates="predictions")
    model_version: Mapped[ModelVersion] = relationship()
    explanation: Mapped[Explanation | None] = relationship(back_populates="prediction", uselist=False,
                                                          cascade="all, delete-orphan", passive_deletes=True)


class Explanation(Base):
    __tablename__ = "explanations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    prediction_id: Mapped[int] = mapped_column(ForeignKey("predictions.id", ondelete="CASCADE"), unique=True)
    target: Mapped[str] = mapped_column(String(120))
    base_value: Mapped[float] = mapped_column(Float)
    contributions: Mapped[list] = mapped_column(JSON, default=list)

    prediction: Mapped[Prediction] = relationship(back_populates="explanation")


class Review(Base):
    __tablename__ = "reviews"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("events.id", ondelete="CASCADE"), index=True)
    prediction_id: Mapped[int | None] = mapped_column(ForeignKey("predictions.id", ondelete="SET NULL"))
    reviewer: Mapped[str] = mapped_column(String(80))
    decision: Mapped[str] = mapped_column(String(24))  # MANOEUVRE | NO-MANOEUVRE | MONITOR
    comment: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    event: Mapped[Event] = relationship(back_populates="reviews")


class Alert(Base):
    """A MANOEUVRE-level live close approach (or a test alert): one row per pair and time of closest approach."""
    __tablename__ = "alerts"
    __table_args__ = (UniqueConstraint("norad_id_1", "norad_id_2", "tca_minute", name="uq_alert_pair_tca"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    norad_id_1: Mapped[int] = mapped_column(Integer)
    name_1: Mapped[str] = mapped_column(String(120))
    norad_id_2: Mapped[int] = mapped_column(Integer)
    name_2: Mapped[str] = mapped_column(String(120))
    tca_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    tca_minute: Mapped[str] = mapped_column(String(16))  # YYYY-MM-DDTHH:MM, the de-duplication key with the pair
    miss_distance_km: Mapped[float] = mapped_column(Float)
    relative_speed_km_s: Mapped[float] = mapped_column(Float)
    pc: Mapped[float] = mapped_column(Float)
    ai_risk: Mapped[float | None] = mapped_column(Float, nullable=True)
    recommendation: Mapped[str] = mapped_column(String(24))
    is_test: Mapped[bool] = mapped_column(Boolean, default=False)
    read: Mapped[bool] = mapped_column(Boolean, default=False)
    telegram_sent: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class WatchItem(Base):
    """A satellite on the watch list: its Manoeuvre-level approaches from this project's screen also become alerts."""
    __tablename__ = "watchlist"

    norad_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    name: Mapped[str] = mapped_column(String(120))
    added_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
