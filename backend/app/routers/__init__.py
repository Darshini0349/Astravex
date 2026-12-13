"""API routers, all mounted under ``/api``."""
from backend.app.routers import alerts, events, satellites, health, models, orbital, predict, reports, stats

ALL = [health.router, stats.router, events.router, predict.router, models.router, reports.router, orbital.router, alerts.router, satellites.router]
