"""Alert service: MANOEUVRE-level live close approaches in the next 48 h become alerts.

* stored in the ``alerts`` table, one row per pair and TCA (same pair within 10 minutes of a stored TCA = same alert)
* shown by the dashboard bell (unread count + list)
* sent to Telegram when TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set; skipped quietly otherwise. To avoid a flood
  on the first run, one check sends at most TELEGRAM_MAX_PER_CHECK messages plus a one-line digest of the rest.
"""
from __future__ import annotations

import logging
import os
import threading
from datetime import datetime, timedelta, timezone

import requests
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.models import Alert

log = logging.getLogger(__name__)
WINDOW_H = 48.0
SAME_TCA = timedelta(minutes=10)
TELEGRAM_MAX_PER_CHECK = 5
TELEGRAM_URL = "https://api.telegram.org/bot{token}/sendMessage"
DASHBOARD_URL = os.environ.get("SW5_PUBLIC_URL", "http://localhost:8090")


def telegram_configured() -> bool:
    return bool(os.environ.get("TELEGRAM_BOT_TOKEN", "").strip() and os.environ.get("TELEGRAM_CHAT_ID", "").strip())


def send_telegram(text: str) -> bool:
    """Send one message; False (never an exception) when not configured or Telegram refuses."""
    if not telegram_configured():
        return False
    try:
        r = requests.post(TELEGRAM_URL.format(token=os.environ["TELEGRAM_BOT_TOKEN"].strip()),
                          json={"chat_id": os.environ["TELEGRAM_CHAT_ID"].strip(), "text": text,
                                "disable_web_page_preview": True}, timeout=10)
        return r.status_code == 200
    except requests.RequestException:
        return False


def link(a: Alert) -> str:
    return f"{DASHBOARD_URL}/orbit?sat={a.norad_id_1}"


def message(a: Alert) -> str:
    left = a.tca_utc - datetime.now(timezone.utc)
    hours = max(left.total_seconds() / 3600, 0)
    pc = f"1 in {round(1 / a.pc):,}" if a.pc > 0 else "0"
    head = "TEST ALERT (not a real event)\n" if a.is_test else ""
    ai = f"\nAI risk: {a.ai_risk:.0%}" if a.ai_risk is not None else ""
    return (f"{head}ASTRAVEX: {a.recommendation} – close approach\n{a.name_1} ({a.norad_id_1}) × {a.name_2} ({a.norad_id_2})\n"
            f"Closest approach: {a.tca_utc:%Y-%m-%d %H:%M} UTC (in {hours:.1f} h)\n"
            f"Miss distance: {a.miss_distance_km * 1000:,.0f} m · {a.relative_speed_km_s:.1f} km/s\n"
            f"Pc ≈ {pc} (assumed covariance){ai}\n3-D view: {link(a)}")


def _exists(s: Session, id1: int, id2: int, tca: datetime) -> bool:
    q = select(func.count()).select_from(Alert).where(
        Alert.norad_id_1 == id1, Alert.norad_id_2 == id2, Alert.tca_utc > tca - SAME_TCA, Alert.tca_utc < tca + SAME_TCA)
    return bool(s.scalar(q))


def record(s: Session, *, id1: int, name1: str, id2: int, name2: str, tca: datetime, miss_km: float, speed: float,
           pc: float, ai: float | None, rec: str = "MANOEUVRE", test: bool = False) -> Alert | None:
    """Store an alert unless the same pair already has one at (about) the same TCA."""
    if id1 > id2:
        id1, id2, name1, name2 = id2, id1, name2, name1
    if not test and _exists(s, id1, id2, tca):
        return None
    a = Alert(norad_id_1=id1, name_1=name1, norad_id_2=id2, name_2=name2, tca_utc=tca,
              tca_minute=tca.strftime("%Y-%m-%dT%H:%M") + (f"#{datetime.now(timezone.utc).timestamp():.0f}" if test else ""),
              miss_distance_km=miss_km, relative_speed_km_s=speed, pc=pc, ai_risk=ai, recommendation=rec, is_test=test)
    s.add(a)
    s.flush()
    return a


def check(s: Session) -> dict:
    """Turn new MANOEUVRE-level approaches of the next 48 h into alerts; send Telegram for the closest new ones."""
    from backend.app.services import bridge, live_orbits

    buckets, _, _ = live_orbits.conjunction_report(per_bucket=500, hours=WINDOW_H)
    new: list[Alert] = []
    for name, _count, rows, pcs in buckets:
        if name != "MANOEUVRE":
            continue
        for r, pc in zip(rows, pcs):
            ai = bridge.score_conjunction(r, pc)
            a = record(s, id1=r.norad_id_1, name1=r.name_1, id2=r.norad_id_2, name2=r.name_2, tca=r.tca_utc,
                       miss_km=r.min_range_km, speed=r.relative_speed_km_s, pc=pc, ai=ai[0] if ai else None)
            if a:
                new.append(a)
    # watched satellites: this project's own screen against every tracked object (cached per catalogue)
    from sqlalchemy import select as _select

    from backend.app.models import WatchItem
    from backend.app.services import inspector
    for w in s.scalars(_select(WatchItem)).all():
        try:
            rk = inspector.risk(w.norad_id, WINDOW_H)
        except Exception:  # noqa: BLE001 - one object failing must not stop the others
            continue
        for r in rk["approaches"]:
            if r["recommendation"] != "MANOEUVRE":
                continue
            a = record(s, id1=w.norad_id, name1=w.name, id2=r["norad_id"], name2=r["name"], tca=r["tca_utc"],
                       miss_km=r["miss_distance_km"], speed=r["relative_speed_km_s"], pc=r["pc"], ai=r["ai_risk"])
            if a:
                new.append(a)
    sent = 0
    if new and telegram_configured():
        for a in sorted(new, key=lambda x: x.miss_distance_km)[:TELEGRAM_MAX_PER_CHECK]:
            a.telegram_sent = send_telegram(message(a))
            sent += a.telegram_sent
        rest = len(new) - min(len(new), TELEGRAM_MAX_PER_CHECK)
        if rest > 0:
            send_telegram(f"ASTRAVEX: and {rest} more MANOEUVRE-level approaches in the next 48 h. "
                          f"Open the dashboard: {DASHBOARD_URL}")
    s.commit()
    return {"new": len(new), "telegram_sent": sent, "telegram": telegram_configured()}


def send_test(s: Session) -> Alert:
    tca = datetime.now(timezone.utc) + timedelta(hours=30)
    a = record(s, id1=25544, name1="ISS (ZARYA)", id2=99999, name2="TEST OBJECT", tca=tca, miss_km=0.12, speed=9.8,
               pc=2.5e-4, ai=None, test=True)
    assert a is not None
    a.telegram_sent = send_telegram(message(a))
    s.commit()
    return a


def start_background(db, interval_s: float) -> threading.Thread | None:
    """Check every interval_s seconds in a daemon thread (interval 0 = off, as in the tests)."""
    if interval_s <= 0:
        return None

    def loop() -> None:
        stop = threading.Event()
        stop.wait(20)
        while True:
            try:
                with db.session() as s:
                    log.info("alert check: %s", check(s))
            except Exception as e:  # noqa: BLE001 - live data can be down; try again next time
                log.warning("alert check failed: %s", e)
            stop.wait(interval_s)

    t = threading.Thread(target=loop, name="alerts", daemon=True)
    t.start()
    return t
