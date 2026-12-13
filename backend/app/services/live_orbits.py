"""Live public orbit data from CelesTrak (and Space-Track, with an account), for the Orbit lab only.

* ``active_catalog()``         every active satellite (CelesTrak GP, group "active"), ready to propagate as one array
* ``sky_catalog()``            every tracked object (Space-Track GP, with an account in .env), else the active one
* ``fetch_tle(norad_id)``      the current TLE of one catalogued object (from the active catalogue when it holds it)
* ``fetch_conjunctions(n)``    the top upcoming conjunctions from CelesTrak SOCRATES (sorted by maximum probability)
* ``conjunctions_for(id, n)``  the upcoming SOCRATES conjunctions of one object
* ``satcat()``                 the satellite catalogue: owner, launch date, object type, status and orbit size
* ``screen_object(id, ...)``   this project's own SGP4 screen of one object against the active catalogue

Nothing here feeds the ML model: the model was trained on ESA CDMs, which TLEs and SOCRATES summaries cannot replace.
CelesTrak asks clients not to download unchanged data again (GP data changes at most every ~2 h, SOCRATES three
times a day), so every download is cached in memory and, when ``SW5_LIVE_CACHE_DIR`` is set, on disk: the disk copy
survives API restarts and is reused, stale, when CelesTrak cannot be reached.
"""
from __future__ import annotations

import csv
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests

from orbital_engine.propagation import TLE, TLEError, parse_tle
from orbital_engine.regimes import orbit_from_altitudes
from orbital_engine.sky import SatelliteSet, screen_against

GP_URL = "https://celestrak.org/NORAD/elements/gp.php"
GP_ACTIVE = {"GROUP": "active", "FORMAT": "tle"}
SOCRATES_URL = "https://celestrak.org/SOCRATES/sort-maxProb.csv"  # ~20 MB: every conjunction of the next 7 days
SATCAT_URL = "https://celestrak.org/pub/satcat.csv"  # every catalogued object: owner, launch, type, orbit size
SATCAT_TTL_S = 24 * 3600
TLE_TTL_S = 2 * 3600
SOCRATES_TTL_S = 4 * 3600
SCREEN_TTL_S = 10 * 60
SCREEN_LISTED = 1000  # approaches returned per screen, closest first (the screen counts them all)
FAILURE_TTL_S = 120     # a failed download is not retried for two minutes
MIN_TTL_S = 300         # data served from an old disk copy is checked again after five minutes
STALE_MAX_S = 3 * 86400  # how old a disk copy may be when CelesTrak cannot be reached
TIMEOUT_S = 20
CACHE_DIR_ENV = "SW5_LIVE_CACHE_DIR"
DOCKED_SPEED_KM_S = 0.05  # SOCRATES lists docked modules (e.g. a station and its visiting craft) at ~0 km/s
FIRST_UNPUBLISHED_ID = 100_000  # SOCRATES screens new objects whose elements CelesTrak does not publish (GP answers 404)
SPACETRACK_LOGIN_URL = "https://www.space-track.org/ajaxauth/login"
SPACETRACK_LOGOUT_URL = "https://www.space-track.org/ajaxauth/logout"
# Space-Track's recommended query for every propagable object in orbit (TLE lines hold NORAD IDs below 100,000)
SPACETRACK_GP_URL = ("https://www.space-track.org/basicspacedata/query/class/gp/NORAD_CAT_ID/%3C100000/"
                     "decay_date/null-val/epoch/%3Enow-10/orderby/norad_cat_id/format/3le")
SPACETRACK_ENV = ("SPACETRACK_USERNAME", "SPACETRACK_PASSWORD")
SPACETRACK_TTL_S = 2 * 3600     # Space-Track allows the full catalogue once an hour: it is fetched at most every two
SPACETRACK_RETRY_S = 3600       # after a failure, once an hour at most (repeated failed logins can lock an account)
SPACETRACK_TIMEOUT_S = 120      # the full catalogue is ~6 MB
SPACETRACK_SETUP = ("Debris, rocket bodies and dead satellites need the full catalogue from Space-Track.org: create a "
                    "free account there, put it in SPACETRACK_USERNAME and SPACETRACK_PASSWORD in .env and restart")
ACTIVE_STATUS = {"+", "P", "B", "S", "X"}  # SATCAT codes of a working payload (CelesTrak's "active" group)

OBJECT_TYPES = {"PAY": "Payload", "R/B": "Rocket body", "DEB": "Debris", "UNK": "Unknown"}
OPS_STATUS = {"+": "Operational", "-": "Nonoperational", "P": "Partially operational", "B": "Backup / standby",
              "S": "Spare", "X": "Extended mission", "D": "Decayed", "?": "Unknown"}

_lock = threading.Lock()
_cache: dict[str, tuple[float, object]] = {}  # key -> (monotonic expiry, value or _Failure)
_key_locks: dict[str, threading.Lock] = {}
_MISS = object()
_last: dict = {}  # the latest catalogue from each source, kept after it expires for single-object lookups


class LiveDataError(Exception):
    """CelesTrak could not be reached or returned something unusable."""


class ObjectNotFound(LiveDataError):
    """CelesTrak has no current element set for that catalogue number."""


@dataclass(frozen=True)
class _Failure:
    error: LiveDataError


@dataclass(frozen=True)
class LiveTLE:
    norad_id: int
    name: str
    tle: str  # name line + two element lines
    epoch_utc: datetime
    fetched_utc: datetime


@dataclass(frozen=True)
class LiveConjunction:
    norad_id_1: int
    name_1: str
    norad_id_2: int
    name_2: str
    tca_utc: datetime
    min_range_km: float
    relative_speed_km_s: float
    max_prob: float


# ------------------------------------------------------------------------------------------------ caching


def _fresh(key: str):
    with _lock:
        hit = _cache.get(key)
    if hit is None or time.monotonic() >= hit[0]:
        return _MISS
    if isinstance(hit[1], _Failure):
        err = hit[1].error
        raise type(err)(str(err))
    return hit[1]


def _cached(key: str, ttl_s: float, load, failure_ttl_s: float = FAILURE_TTL_S, min_ttl_s: float = MIN_TTL_S):
    """``load()`` once per ``ttl_s`` (counted from the value's ``fetched_utc``, if it has one), one caller at a time
    per key so that simultaneous first requests share a single download; a failure is remembered for
    ``failure_ttl_s``, and a value from an old disk copy is checked again after ``min_ttl_s``."""
    value = _fresh(key)
    if value is not _MISS:
        return value
    with _lock:
        key_lock = _key_locks.setdefault(key, threading.Lock())
    with key_lock:
        value = _fresh(key)
        if value is not _MISS:
            return value
        try:
            value = load()
        except LiveDataError as e:
            with _lock:
                _cache[key] = (time.monotonic() + failure_ttl_s, _Failure(e))
            raise
        fetched = getattr(value, "fetched_utc", None)
        age = (datetime.now(timezone.utc) - fetched).total_seconds() if isinstance(fetched, datetime) else 0.0
        with _lock:
            _cache[key] = (time.monotonic() + max(ttl_s - max(age, 0.0), min(min_ttl_s, ttl_s)), value)
        return value


def _peek(key: str):
    """The cached value if it is fresh, else None; never loads."""
    try:
        value = _fresh(key)
    except LiveDataError:
        return None
    return None if value is _MISS else value


def clear_cache() -> None:
    with _lock:
        _cache.clear()
        _key_locks.clear()
        _last.clear()


def _get(url: str, params: dict | None = None, stream: bool = False, not_found: str | None = None) -> requests.Response:
    try:
        r = requests.get(url, params=params, timeout=TIMEOUT_S, stream=stream)
    except requests.RequestException as e:
        raise LiveDataError(f"CelesTrak is unreachable ({type(e).__name__}); check the internet connection") from None
    if r.status_code == 404 and not_found:
        r.close()
        raise ObjectNotFound(not_found)
    if r.status_code == 403:
        r.close()
        raise LiveDataError("CelesTrak refused the download (HTTP 403). It limits repeated downloads of data that "
                            "has not changed; try again in about two hours")
    if r.status_code != 200:
        r.close()
        raise LiveDataError(f"CelesTrak answered HTTP {r.status_code}; try again later")
    return r


def _cache_file(name: str) -> Path | None:
    d = os.environ.get(CACHE_DIR_ENV, "").strip()
    return Path(d) / name if d else None


def _read_disk(f: Path | None, max_age_s: float) -> tuple[str, datetime] | None:
    if f is None:
        return None
    try:
        mtime = f.stat().st_mtime
        if not 0 <= time.time() - mtime < max_age_s:
            return None
        return f.read_text(encoding="utf-8"), datetime.fromtimestamp(mtime, timezone.utc)
    except OSError:
        return None


def _download(name: str, url: str, params: dict | None, ttl_s: float) -> tuple[str, datetime]:
    """A CelesTrak file as text with the time it was fetched (see ``_disk_cached``)."""
    def fetch() -> str:
        r = _get(url, params)
        try:
            return r.content.decode("utf-8", errors="replace")
        except requests.RequestException as e:
            raise LiveDataError(f"reading {name} from CelesTrak failed ({type(e).__name__})") from None
        finally:
            r.close()
    return _disk_cached(name, ttl_s, fetch)


def _disk_cached(name: str, ttl_s: float, fetch) -> tuple[str, datetime]:
    """``fetch()`` with the time it was fetched; from the disk copy while that is younger than ttl_s, and from an
    older one (up to three days) when fetching fails."""
    f = _cache_file(name)
    hit = _read_disk(f, ttl_s)
    if hit:
        return hit
    try:
        text = fetch()
    except LiveDataError:
        stale = _read_disk(f, STALE_MAX_S)
        if stale:
            return stale
        raise
    fetched = datetime.now(timezone.utc)
    if f is not None:
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_name(f.name + ".part")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, f)
        except OSError:
            pass  # a read-only or full disk only costs the cache
    return text, fetched


# ------------------------------------------------------------------------------------------------ active catalogue


@dataclass(frozen=True)
class LiveCatalog:
    fetched_utc: datetime
    sats: SatelliteSet
    source: str = "celestrak"  # "spacetrack": every tracked object in orbit; "celestrak": active satellites only

    @property
    def version(self) -> str:
        return ("st-" if self.source == "spacetrack" else "") + self.fetched_utc.strftime("%Y%m%dT%H%M%SZ")


ActiveCatalog = LiveCatalog  # its earlier name


def parse_gp_group(text: str) -> list[TLE]:
    """Name line + two element lines per object (CelesTrak FORMAT=tle); malformed sets and repeats are skipped."""
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    out: list[TLE] = []
    seen: set[int] = set()
    i = 0
    while i < len(lines) - 1:
        if not (lines[i].startswith("1 ") and lines[i + 1].startswith("2 ")):
            i += 1
            continue
        prev = lines[i - 1] if i else ""
        name = prev.removeprefix("0 ").strip() if prev and not prev.startswith(("1 ", "2 ")) else None
        try:
            tle = parse_tle(f"{lines[i]}\n{lines[i + 1]}", name=name or None)
        except TLEError:
            i += 2
            continue
        if tle.norad_id not in seen:
            seen.add(tle.norad_id)
            out.append(tle)
        i += 2
    return out


def active_catalog() -> LiveCatalog:
    def load() -> LiveCatalog:
        text, fetched = _download("gp-active.tle", GP_URL, GP_ACTIVE, TLE_TTL_S)
        tles = parse_gp_group(text)
        if not tles:
            raise LiveDataError("CelesTrak returned no active satellites; try again later")
        cat = LiveCatalog(fetched, SatelliteSet(tles))
        _last["active"] = cat
        return cat
    return _cached("active", TLE_TTL_S, load)


# ------------------------------------------------------------------------------------------------ full catalogue


def spacetrack_configured() -> bool:
    return bool(os.environ.get(SPACETRACK_ENV[0], "").strip() and os.environ.get(SPACETRACK_ENV[1], ""))


def _spacetrack_fetch() -> str:
    """Log in, download every propagable object's elements and log out: three requests, far inside Space-Track's
    limits (under 30 a minute and 300 an hour; the full catalogue at most once an hour)."""
    user, password = os.environ.get(SPACETRACK_ENV[0], "").strip(), os.environ.get(SPACETRACK_ENV[1], "")
    try:
        with requests.Session() as s:
            r = s.post(SPACETRACK_LOGIN_URL, data={"identity": user, "password": password}, timeout=TIMEOUT_S)
            if r.status_code != 200 or "failed" in r.text.lower():
                raise LiveDataError("Space-Track rejected the login: check SPACETRACK_USERNAME and SPACETRACK_PASSWORD "
                                    "in .env, then restart (it is tried at most once an hour, as repeated failed "
                                    "logins can lock the account)")
            try:
                r = s.get(SPACETRACK_GP_URL, timeout=SPACETRACK_TIMEOUT_S)
                text = r.content.decode("utf-8", errors="replace")
            finally:
                try:
                    s.get(SPACETRACK_LOGOUT_URL, timeout=TIMEOUT_S)
                except requests.RequestException:
                    pass
    except requests.RequestException as e:
        raise LiveDataError(f"Space-Track is unreachable ({type(e).__name__}); check the internet connection") from None
    if r.status_code != 200:
        raise LiveDataError(f"Space-Track answered HTTP {r.status_code}; it is tried again in an hour")
    if not text.lstrip().startswith(("0 ", "1 ")):
        raise LiveDataError(f"Space-Track sent no element sets ({text.strip()[:120]}); it is tried again in an hour")
    return text


def full_catalog() -> LiveCatalog:
    """Every tracked object in orbit (Space-Track GP: payloads, rocket bodies and debris); needs an account in .env."""
    if not spacetrack_configured():
        raise LiveDataError(SPACETRACK_SETUP)

    def load() -> LiveCatalog:
        text, fetched = _disk_cached("spacetrack-gp.3le", SPACETRACK_TTL_S, _spacetrack_fetch)
        tles = parse_gp_group(text)
        if not tles:
            raise LiveDataError("Space-Track sent no usable element sets; it is tried again in an hour")
        cat = LiveCatalog(fetched, SatelliteSet(tles), "spacetrack")
        _last["spacetrack"] = cat
        return cat
    return _cached("spacetrack", SPACETRACK_TTL_S, load, failure_ttl_s=SPACETRACK_RETRY_S, min_ttl_s=SPACETRACK_RETRY_S)


def sky_catalog() -> tuple[LiveCatalog, str | None]:
    """The live sky's catalogue: every tracked object when Space-Track is set up and answering, else CelesTrak's
    active satellites, with the reason the full catalogue is not in use."""
    if not spacetrack_configured():
        return active_catalog(), SPACETRACK_SETUP
    try:
        return full_catalog(), None
    except LiveDataError as e:
        return active_catalog(), str(e)


def object_kinds(cat: LiveCatalog) -> list[str]:
    """What each object is: "active", "inactive" (a payload out of service), "rocket", "debris" or "unknown", from
    CelesTrak's SATCAT (from names such as "... DEB" or "... R/B" when that is unavailable)."""
    if cat.source != "spacetrack":
        return ["active"] * len(cat.sats)  # CelesTrak's active group holds only working payloads

    def load() -> list[str]:
        try:
            sc = satcat()
        except LiveDataError:
            sc = {}
        out = []
        for t in cat.sats.tles:
            e = sc.get(t.norad_id)
            kind = e.object_type if e else ("DEB" if " DEB" in t.label else "R/B" if " R/B" in t.label else "")
            if kind == "PAY":
                out.append("active" if e.ops_status in ACTIVE_STATUS else "inactive")
            else:
                out.append({"R/B": "rocket", "DEB": "debris"}.get(kind, "unknown"))
        return out
    return _cached(f"kinds:{cat.version}", TLE_TTL_S, load)


def _loaded_catalog() -> LiveCatalog | None:
    """The catalogue the live sky has loaded, possibly expired (never downloads): the full one when it is set up."""
    for key in (("spacetrack", "active") if spacetrack_configured() else ("active",)):
        cat = _peek(key) or _last.get(key)
        if cat is not None:
            return cat
    return None


# ------------------------------------------------------------------------------------------------ one object


def _missing(norad_id: int) -> str:
    return f"CelesTrak has no public elements for NORAD {norad_id} (decayed, not yet published, or restricted)"


def parse_gp_tle(norad_id: int, text: str, fetched: datetime) -> LiveTLE:
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    if not lines or "no gp data" in text.lower():
        raise ObjectNotFound(_missing(norad_id))
    if len(lines) < 3 or not lines[1].startswith("1 ") or not lines[2].startswith("2 "):
        raise LiveDataError("CelesTrak returned an unexpected format")
    tle_text = "\n".join(lines[:3])
    try:
        tle = parse_tle(tle_text)
    except TLEError as e:
        raise LiveDataError(f"CelesTrak returned an invalid TLE: {e}") from None
    return LiveTLE(norad_id=norad_id, name=lines[0].strip(), tle=tle_text, epoch_utc=tle.epoch, fetched_utc=fetched)


def tle_object(norad_id: int) -> tuple[TLE, datetime, bool]:
    """The element set of one object, when it was fetched, and whether it is in the active catalogue: from that
    catalogue when it is loaded and holds the object (no extra download), else from the GP API."""
    cat = _loaded_catalog()
    if cat is not None and norad_id in cat.sats.index:
        return cat.sats.tles[cat.sats.index[norad_id]], cat.fetched_utc, True
    live = fetch_tle(norad_id)
    return parse_tle(live.tle), live.fetched_utc, False


def fetch_tle(norad_id: int) -> LiveTLE:
    cat = _loaded_catalog()
    if cat is not None and norad_id in cat.sats.index:
        t = cat.sats.tles[cat.sats.index[norad_id]]
        return LiveTLE(norad_id, t.label, f"{t.label}\n{t.line1}\n{t.line2}", t.epoch, cat.fetched_utc)

    def load() -> LiveTLE:
        r = _get(GP_URL, {"CATNR": str(norad_id), "FORMAT": "TLE"}, not_found=_missing(norad_id))
        return parse_gp_tle(norad_id, r.text, datetime.now(timezone.utc))
    return _cached(f"tle:{norad_id}", TLE_TTL_S, load)


# ------------------------------------------------------------------------------------------------ SOCRATES


def _clean_name(s: str) -> str:
    return s.replace("[+]", "").replace("[-]", "").strip()


def _tca_seconds(s: str) -> float:
    s = s.strip()
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        dt = datetime.strptime(s, "%Y-%m-%d %H:%M:%S.%f")
    return dt.replace(tzinfo=timezone.utc).timestamp()


@dataclass(frozen=True)
class SocratesTable:
    """Upcoming, non-docked conjunctions, one row per pair, in file order (highest maximum probability first)."""
    fetched_utc: datetime
    id1: np.ndarray
    id2: np.ndarray
    tca_s: np.ndarray  # Unix seconds
    range_km: np.ndarray
    speed_km_s: np.ndarray
    max_prob: np.ndarray
    names: dict[int, str]

    def rows(self, idx) -> list[LiveConjunction]:
        return [LiveConjunction(
            norad_id_1=int(self.id1[k]), name_1=self.names.get(int(self.id1[k]), ""),
            norad_id_2=int(self.id2[k]), name_2=self.names.get(int(self.id2[k]), ""),
            tca_utc=datetime.fromtimestamp(float(self.tca_s[k]), timezone.utc), min_range_km=float(self.range_km[k]),
            relative_speed_km_s=float(self.speed_km_s[k]), max_prob=float(self.max_prob[k])) for k in idx]

    def upcoming(self, norad_id: int | None = None, limit: int = 20) -> list[LiveConjunction]:
        keep = self.tca_s > time.time()
        if norad_id is not None:
            keep &= (self.id1 == norad_id) | (self.id2 == norad_id)
        return self.rows(np.flatnonzero(keep)[:limit])


def parse_socrates(lines, now: datetime, fetched: datetime | None = None) -> SocratesTable:
    reader = csv.reader(lines)
    header = next(reader, None)
    if not header:
        raise LiveDataError("SOCRATES returned an empty file")
    col = {name.strip(): i for i, name in enumerate(header)}
    try:
        c = [col[k] for k in ("NORAD_CAT_ID_1", "OBJECT_NAME_1", "NORAD_CAT_ID_2", "OBJECT_NAME_2", "TCA",
                              "TCA_RANGE", "TCA_RELATIVE_SPEED", "MAX_PROB")]
    except KeyError as e:
        raise LiveDataError(f"SOCRATES changed its format (no {e.args[0]} column)") from None
    now_s = now.timestamp()
    cols: list[list] = [[], [], [], [], [], []]
    names: dict[int, str] = {}
    seen: set[tuple[int, int]] = set()
    for row in reader:
        try:
            a, b = int(row[c[0]]), int(row[c[2]])
            tca, rng, spd, prob = _tca_seconds(row[c[4]]), float(row[c[5]]), float(row[c[6]]), float(row[c[7]])
        except (IndexError, TypeError, ValueError):
            continue
        pair = (min(a, b), max(a, b))
        if tca <= now_s or spd < DOCKED_SPEED_KM_S or pair in seen or pair[1] >= FIRST_UNPUBLISHED_ID:
            continue
        seen.add(pair)
        for k, v in enumerate((a, b, tca, rng, spd, prob)):
            cols[k].append(v)
        names.setdefault(a, _clean_name(row[c[1]]))
        names.setdefault(b, _clean_name(row[c[3]]))
    return SocratesTable(fetched or now, np.array(cols[0], np.int64), np.array(cols[1], np.int64),
                         np.array(cols[2], float), np.array(cols[3], float), np.array(cols[4], float),
                         np.array(cols[5], float), names)


def socrates_table() -> SocratesTable:
    def load() -> SocratesTable:
        text, fetched = _download("socrates-maxprob.csv", SOCRATES_URL, None, SOCRATES_TTL_S)
        table = parse_socrates(text.splitlines(), datetime.now(timezone.utc), fetched)
        if not len(table.id1):
            raise LiveDataError("SOCRATES returned no upcoming conjunctions")
        return table
    return _cached("socrates", SOCRATES_TTL_S, load)


# Report rule for the home page: a collision probability from the miss distance alone, with the same assumed
# uncertainty as this project's screen (sigma 100 / 300 / 100 m per object, combined for two objects) and a 10 m
# hard-body radius. Manoeuvre at Pc >= 1e-4 (a common operator threshold), review at Pc >= 1e-6 (ESA's high-risk line).
REPORT_HBR_KM = 0.010
REPORT_SIGMA2_KM2 = (2 ** 0.5 * 0.100) * (2 ** 0.5 * (0.5 * (0.300 ** 2 + 0.100 ** 2)) ** 0.5)
REPORT_LEVELS = (("MANOEUVRE", 1e-4), ("REVIEW REQUIRED", 1e-6), ("NO-MANOEUVRE", 0.0))


def estimated_pc(range_km):
    r = np.asarray(range_km, dtype=float)
    return REPORT_HBR_KM ** 2 / (2 * REPORT_SIGMA2_KM2) * np.exp(-(r ** 2) / (2 * REPORT_SIGMA2_KM2))


LOW_CONFIDENCE_DAYS = 7.0  # elements older than this: SGP4 errors of ~10+ km, treat the prediction as low confidence


def epoch_ages(ids) -> dict[int, float]:
    """Age in days of each object's elements in the live sky catalogue (objects not in it are left out)."""
    cat, _ = sky_catalog()
    index = _cached(f"epochs:{cat.version}", SPACETRACK_TTL_S,
                    lambda: dict(zip(cat.sats.norad_ids.tolist(), cat.sats.epoch_s.tolist())))
    now = time.time()
    return {int(i): (now - index[int(i)]) / 86400.0 for i in ids if int(i) in index}


def catalog_fetched_utc() -> datetime | None:
    try:
        return sky_catalog()[0].fetched_utc
    except LiveDataError:
        return None


def conjunction_report(per_bucket: int = 50, hours: float = 48.0) -> tuple[list[tuple[str, int, list[LiveConjunction], list[float]]], int, datetime]:
    """Upcoming SOCRATES conjunctions within `hours`, sorted into manoeuvre / review / no manoeuvre; closest first."""
    t = socrates_table()
    now = time.time()
    keep = np.flatnonzero((t.tca_s > now) & (t.tca_s <= now + hours * 3600.0))
    pc = estimated_pc(t.range_km[keep])
    out, upper = [], np.inf
    for name, lower in REPORT_LEVELS:
        mask = (pc >= lower) & (pc < upper)
        idx = keep[mask]
        order = idx[np.argsort(t.range_km[idx], kind="stable")][:per_bucket]
        out.append((name, int(mask.sum()), t.rows(order), estimated_pc(t.range_km[order]).tolist()))
        upper = lower
    return out, len(keep), t.fetched_utc


def fetch_conjunctions(limit: int = 20) -> tuple[list[LiveConjunction], datetime]:
    table = socrates_table()
    return table.upcoming(limit=limit), table.fetched_utc


def conjunctions_for(norad_id: int, limit: int = 20) -> tuple[list[LiveConjunction], datetime]:
    table = socrates_table()
    return table.upcoming(norad_id, limit), table.fetched_utc


# ------------------------------------------------------------------------------------------------ SATCAT


def _float(s: str | None) -> float | None:
    try:
        return float(s) if s not in (None, "") else None
    except ValueError:
        return None


@dataclass(frozen=True, slots=True)
class SatcatEntry:
    name: str
    object_id: str      # international designator, e.g. 1998-067A
    object_type: str    # PAY, R/B, DEB, UNK
    ops_status: str     # +, -, P, B, S, X, D, ?
    owner: str
    launch_date: str
    launch_site: str
    period_min: float | None
    inclination_deg: float | None
    apogee_km: float | None
    perigee_km: float | None

    def orbit(self) -> dict | None:
        vals = (self.perigee_km, self.apogee_km, self.period_min, self.inclination_deg)
        return None if any(v is None for v in vals) else orbit_from_altitudes(*vals)


def parse_satcat(lines) -> dict[int, SatcatEntry]:
    """NORAD ID -> catalogue entry, for objects still in Earth orbit."""
    out: dict[int, SatcatEntry] = {}
    for row in csv.DictReader(lines):
        try:
            if row.get("DECAY_DATE") or (row.get("ORBIT_CENTER") or "EA") != "EA":
                continue
            out[int(row["NORAD_CAT_ID"])] = SatcatEntry(
                (row.get("OBJECT_NAME") or "").strip(), (row.get("OBJECT_ID") or "").strip(),
                (row.get("OBJECT_TYPE") or "").strip(), (row.get("OPS_STATUS_CODE") or "").strip(),
                (row.get("OWNER") or "").strip(), (row.get("LAUNCH_DATE") or "").strip(),
                (row.get("LAUNCH_SITE") or "").strip(), _float(row.get("PERIOD")), _float(row.get("INCLINATION")),
                _float(row.get("APOGEE")), _float(row.get("PERIGEE")))
        except (KeyError, TypeError, ValueError):
            continue
    return out


class SatcatTable(dict):
    """NORAD ID -> SatcatEntry, with the time the catalogue was fetched."""
    fetched_utc: datetime


def satcat() -> SatcatTable:
    def load() -> SatcatTable:
        text, fetched = _download("satcat.csv", SATCAT_URL, None, SATCAT_TTL_S)
        out = SatcatTable(parse_satcat(text.splitlines()))
        out.fetched_utc = fetched
        return out
    return _cached("satcat", SATCAT_TTL_S, load)


def catalogue_entry(norad_id: int) -> SatcatEntry | None:
    """The SATCAT entry of one object; None (never an error) when the catalogue is unavailable."""
    try:
        return satcat().get(norad_id)
    except LiveDataError:
        return None


def catalogue_orbits(ids: set[int]) -> dict[int, dict]:
    """Orbit summaries for the given objects; empty (never an error) when the catalogue is unavailable."""
    try:
        cat = satcat()
    except LiveDataError:
        return {}
    out = {}
    for i in ids:
        orbit = cat[i].orbit() if i in cat else None
        if orbit:
            out[i] = orbit
    return out


# ------------------------------------------------------------------------------------------------ own screening


def screen_object(norad_id: int, hours: float = 24.0, start: datetime | None = None) -> dict:
    """This project's SGP4 screen of one object against the live sky's catalogue, cached for ten minutes."""
    cat, _ = sky_catalog()
    tle, _, _ = tle_object(norad_id)
    if start is None:
        now = datetime.now(timezone.utc)
        start = now.replace(second=0, microsecond=0) - timedelta(minutes=now.minute % 10)
    key = f"screen:{norad_id}:{cat.version}:{start.isoformat()}:{hours}"
    return _cached(key, SCREEN_TTL_S, lambda: {**screen_against(cat.sats, tle, start, hours=hours, max_results=SCREEN_LISTED),
                                               "source": cat.source})


__all__ = ["LiveDataError", "ObjectNotFound", "LiveTLE", "LiveConjunction", "ActiveCatalog", "LiveCatalog", "SatcatEntry",
           "SocratesTable", "active_catalog", "full_catalog", "sky_catalog", "object_kinds", "spacetrack_configured", "fetch_tle", "tle_object", "fetch_conjunctions", "conjunctions_for",
           "socrates_table", "parse_gp_group", "parse_gp_tle", "parse_socrates", "parse_satcat", "satcat",
           "catalogue_entry", "catalogue_orbits", "conjunction_report", "estimated_pc", "epoch_ages", "catalog_fetched_utc", "LOW_CONFIDENCE_DAYS", "screen_object", "clear_cache", "OBJECT_TYPES", "OPS_STATUS"]
