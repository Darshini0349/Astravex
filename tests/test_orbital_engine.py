"""Orbital engine: SGP4 verification values, frame conversions, TCA search and the 2-D collision probability."""
from __future__ import annotations

import json
from datetime import datetime, timedelta

import numpy as np
import pytest

pytest.importorskip("sgp4")

from orbital_engine.conjunction import find_approaches, max_pc_isotropic, pc_2d, pc_from_states  # noqa: E402
from orbital_engine.coordinate_frames import ecef_to_geodetic, gmst82, rtn_basis, teme_to_ecef, to_rtn  # noqa: E402
from orbital_engine.coordinate_frames.frames import OMEGA_EARTH, WGS84_A, WGS84_E2  # noqa: E402
from orbital_engine.propagation import TLE, Propagator, TLEError, parse_tle  # noqa: E402
from orbital_engine.propagation.sgp4_propagator import julian_date_split  # noqa: E402
from orbital_engine.propagation.tle import checksum  # noqa: E402
from orbital_engine.supplementary import DISCLAIMER, screen_pair  # noqa: E402

# Vanguard 1: the first case of the SGP4 verification set (Vallado, Crawford, Hujsak & Kelso 2006, AIAA 2006-6753)
L1 = "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753"
L2 = "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667"


def with_field(line: str, start: int, stop: int, value: str) -> str:
    """Replace columns [start, stop) of a TLE line and recompute its checksum."""
    body = line[:start] + value + line[stop:68]
    return body + str(checksum(body))


# --------------------------------------------------------------------------------------------------- TLE parsing


def test_checksum_and_parse_forms():
    assert checksum(L1) == int(L1[68]) and checksum(L2) == int(L2[68])
    tle = parse_tle(f"VANGUARD 1\n{L1}\n{L2}\n")
    assert (tle.name, tle.norad_id, tle.label) == ("VANGUARD 1", 5, "VANGUARD 1")
    assert parse_tle(f"0 VANGUARD 1\n{L1}\n{L2}").name == "VANGUARD 1"
    assert parse_tle(f"  {L1}  \n\n{L2}").label == "NORAD 5"


@pytest.mark.parametrize("text, match", [
    (L1, "expected 2 or 3"),
    (f"{L1[:68]}0\n{L2}", "checksum"),
    (f"{L1}\n{L2[:60]}", "characters"),
    (f"{L2}\n{L1}", "must start"),
    (f"{L1}\n{with_field(L2, 2, 7, '00006')}", "catalogue"),
])
def test_parse_rejects_malformed_tles(text, match):
    with pytest.raises(TLEError, match=match):
        parse_tle(text)


def test_epoch_and_julian_date():
    tle = TLE(L1, L2)
    assert tle.epoch.isoformat().startswith("2000-06-27T18:50:19.7")
    whole, frac = julian_date_split(tle.epoch)
    assert whole[0] + frac[0] == pytest.approx(2451723.28495062, abs=1e-8)
    assert frac[0] == pytest.approx(0.78495062, abs=1e-8)
    assert TLE(L1[:18] + "98" + L1[20:], L2).epoch.year == 1998  # two-digit years 57-99 are 19xx


# --------------------------------------------------------------------------------------------------- SGP4


@pytest.mark.parametrize("tsince, r_ref, v_ref", [
    (0.0, (7022.465292664064, -1400.0829675535551, 0.03995155416521326),
     (1.8938410145129514, 6.405893759209842, 4.534807250354738)),
    (360.0, (-7154.031202015707, -3783.176825036568, -3536.1941229422155),
     (4.741887408996156, -4.151817765373694, -2.0939354249073663)),
])
def test_sgp4_matches_the_verification_values(tsince, r_ref, v_ref):
    prop = Propagator(parse_tle(f"{L1}\n{L2}"))
    r, v = prop.state_tsince(tsince)
    np.testing.assert_allclose(r, r_ref, atol=1e-6)
    np.testing.assert_allclose(v, v_ref, atol=1e-9)
    # the UTC interface agrees with minutes-since-epoch (to a few centimetres, from datetime rounding)
    rr, vv = prop.state(prop.tle.epoch + timedelta(minutes=tsince))
    np.testing.assert_allclose(rr[0], r_ref, atol=1e-3)
    np.testing.assert_allclose(vv[0], v_ref, atol=1e-6)


# --------------------------------------------------------------------------------------------------- frames


def test_gmst_at_j2000_and_sidereal_rate():
    assert np.rad2deg(gmst82(2451545.0)) == pytest.approx(280.46061837, abs=1e-7)
    advance = np.rad2deg(gmst82(2451546.0) - gmst82(2451545.0)) % 360.0
    assert advance == pytest.approx(0.98564736629, abs=1e-6)  # 360.9856...deg per solar day


def test_geodetic_reference_points_and_round_trip():
    b = WGS84_A * np.sqrt(1.0 - WGS84_E2)
    lat, lon, alt = ecef_to_geodetic([[WGS84_A, 0.0, 0.0], [0.0, 0.0, b], [0.0, 0.0, -b - 100.0]])
    np.testing.assert_allclose(lat, [0.0, 90.0, -90.0], atol=1e-9)
    np.testing.assert_allclose(alt, [0.0, 0.0, 100.0], atol=1e-9)
    assert lon[0] == pytest.approx(0.0)

    phi = np.deg2rad([45.0, -33.3, 80.0, 0.5])
    lam = np.deg2rad([30.0, 150.0, -120.0, 179.9])
    h = np.array([500.0, 0.0, 3000.0, 35786.0])
    n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * np.sin(phi) ** 2)
    xyz = np.column_stack([(n + h) * np.cos(phi) * np.cos(lam), (n + h) * np.cos(phi) * np.sin(lam),
                           (n * (1.0 - WGS84_E2) + h) * np.sin(phi)])
    lat, lon, alt = ecef_to_geodetic(xyz)
    np.testing.assert_allclose(lat, np.rad2deg(phi), atol=1e-8)
    np.testing.assert_allclose(lon, np.rad2deg(lam), atol=1e-8)
    np.testing.assert_allclose(alt, h, atol=1e-6)


def test_teme_to_ecef_rotation_and_earth_fixed_velocity():
    jd = 2451545.0
    theta = gmst82(jd)
    r = np.array([[7000.0, 0.0, 1000.0]])
    v = np.cross([0.0, 0.0, OMEGA_EARTH], r)  # a point co-rotating with the Earth
    r_ef, v_ef = teme_to_ecef(r, v, jd)
    np.testing.assert_allclose(r_ef[0], [7000.0 * np.cos(theta), -7000.0 * np.sin(theta), 1000.0], atol=1e-9)
    np.testing.assert_allclose(v_ef, 0.0, atol=1e-12)


def test_rtn_basis_is_a_right_handed_orthonormal_frame():
    r, v = np.array([7022.47, -1400.08, 0.04]), np.array([1.894, 6.406, 4.535])
    basis = rtn_basis(r, v)
    np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(basis) == pytest.approx(1.0)
    np.testing.assert_allclose(to_rtn(r, r, v), [np.linalg.norm(r), 0.0, 0.0], atol=1e-9)
    v_rtn = to_rtn(v, r, v)
    assert v_rtn[2] == pytest.approx(0.0, abs=1e-12) and v_rtn[1] > 0  # in-plane and prograde


# --------------------------------------------------------------------------------------------------- probability


@pytest.mark.parametrize("radius, sigma", [(0.02, 0.01), (0.01, 0.1), (0.005, 1.0)])
def test_pc_2d_centred_isotropic_matches_the_closed_form(radius, sigma):
    expected = 1.0 - np.exp(-radius**2 / (2.0 * sigma**2))
    assert pc_2d([0.0, 0.0], np.eye(2) * sigma**2, radius) == pytest.approx(expected, rel=1e-6)


def test_pc_2d_is_rotation_invariant_and_has_the_small_disc_limit():
    miss, cov, radius = np.array([0.3, 0.1]), np.array([[0.04, 0.012], [0.012, 0.09]]), 0.005
    a = np.deg2rad(37.0)
    q = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pc = pc_2d(miss, cov, radius)
    assert pc_2d(q @ miss, q @ cov @ q.T, radius) == pytest.approx(pc, rel=1e-8)
    density = np.exp(-0.5 * miss @ np.linalg.solve(cov, miss)) / (2.0 * np.pi * np.sqrt(np.linalg.det(cov)))
    assert pc == pytest.approx(np.pi * radius**2 * density, rel=1e-3)
    with pytest.raises(ValueError):
        pc_2d(miss, np.zeros((2, 2)), radius)


def test_max_pc_isotropic_is_the_worst_isotropic_case():
    d, radius = 1.0, 0.01
    best = max(pc_2d([d, 0.0], np.eye(2) * s**2, radius) for s in np.geomspace(0.05, 5.0, 400))
    assert best == pytest.approx(max_pc_isotropic(d, radius), rel=1e-3)
    assert max_pc_isotropic(0.005, 0.01) == 1.0


def test_pc_from_states_projects_rtn_covariances_onto_the_encounter_plane():
    # A: RTN = (x, y, z).  B: RTN = (x, z, -y).  Relative velocity (0, -7.5, 7.5) is perpendicular to the miss (0.2, 0, 0)
    r_a, v_a = np.array([7000.0, 0.0, 0.0]), np.array([0.0, 7.5, 0.0])
    r_b, v_b = np.array([7000.2, 0.0, 0.0]), np.array([0.0, 0.0, 7.5])
    cov_a, cov_b = np.diag([0.01, 0.09, 0.04]), np.diag([0.02, 0.16, 0.03])
    # combined inertial covariance diag(0.03, 0.12, 0.20); encounter plane axes x and (y + z)/sqrt(2)
    expected = pc_2d([0.2, 0.0], np.diag([0.03, (0.12 + 0.20) / 2.0]), 0.02)
    assert pc_from_states(r_a, v_a, cov_a, r_b, v_b, cov_b, 0.02) == pytest.approx(expected, rel=1e-9)


# --------------------------------------------------------------------------------------------------- screening


def _linear_pair(p0, u):
    ra0, va = np.array([7000.0, 0.0, 0.0]), np.array([0.0, 7.5, 0.0])

    def state_a(t):
        t = np.asarray(t, float)[:, None]
        return ra0 + va * t, np.repeat(va[None, :], len(t), axis=0)

    def state_b(t):
        r, _ = state_a(t)
        t = np.asarray(t, float)[:, None]
        return r + p0 + u * t, np.repeat((va + u)[None, :], len(t), axis=0)

    return state_a, state_b


def test_find_approaches_recovers_the_tca_of_straight_line_motion():
    # relative position p0 + u t: closest at t = 400 s with miss (1.2, 0.3, 0.6) km, perpendicular to u
    state_a, state_b = _linear_pair(np.array([1.2, -3999.7, 2000.6]), np.array([0.0, 10.0, -5.0]))
    (app,) = find_approaches(state_a, state_b, duration_s=1000.0, step_s=60.0)
    assert app.t_s == pytest.approx(400.0, abs=1e-2)
    assert app.miss_distance_km == pytest.approx(np.sqrt(1.89), abs=1e-4)
    assert app.relative_speed_km_s == pytest.approx(np.sqrt(125.0))
    assert np.linalg.norm(app.miss_rtn_km) == pytest.approx(app.miss_distance_km)
    assert app.miss_rtn_km[2] == pytest.approx(0.6, abs=0.05)  # normal = +z for this equatorial orbit
    assert not app.at_window_edge


def test_find_approaches_flags_a_minimum_on_the_window_edge():
    state_a, state_b = _linear_pair(np.array([1.0, 50.0, 0.0]), np.array([0.0, 2.0, 0.0]))  # receding from t = 0
    (app,) = find_approaches(state_a, state_b, duration_s=600.0, step_s=60.0)
    assert app.at_window_edge and app.t_s == pytest.approx(0.0, abs=1e-2)
    with pytest.raises(ValueError):
        find_approaches(state_a, state_b, duration_s=0.0)


def test_screen_pair_finds_the_node_crossing_of_two_orbit_planes():
    # same elements except a 0.1 deg inclination change: the planes share the line of nodes, and the objects
    # pass each node together, so the separation (~15 km at its widest) collapses at every node crossing
    tle_a = parse_tle(f"{L1}\n{L2}", name="A")
    tle_b = parse_tle(f"{L1}\n{with_field(L2, 8, 16, f'{34.2682 + 0.1:8.4f}')}", name="B")
    # the first crossing is at the TLE epoch, so the window opens 30 min earlier to keep it inside
    out = screen_pair(tle_a, tle_b, tle_a.epoch - timedelta(minutes=30), duration_h=6.0)
    json.dumps(out)  # API-ready

    approaches = out["approaches"]
    assert approaches and approaches[0]["miss_distance_km"] < 1.0
    assert all(0.0 <= a["pc_assumed_covariance"] <= 1.0 for a in approaches)
    ecef = [np.asarray(o["ecef_km"]) for o in out["tracks"]["objects"]]
    assert np.linalg.norm(ecef[0] - ecef[1], axis=1).max() > 5.0

    # the reported TCA is a local minimum of the propagated range
    pa, pb = Propagator(tle_a), Propagator(tle_b)
    tca = tle_a.epoch + timedelta(seconds=float(np.round(
        (np.datetime64(approaches[0]["tca_utc"].replace("+00:00", "")) - np.datetime64(tle_a.epoch.replace(tzinfo=None)))
        / np.timedelta64(1, "ms"))) / 1000.0)
    rng = [np.linalg.norm(pb.state(tca + timedelta(seconds=s))[0] - pa.state(tca + timedelta(seconds=s))[0])
           for s in (-5.0, 0.0, 5.0)]
    assert rng[1] <= min(rng[0], rng[2])
    assert rng[1] == pytest.approx(approaches[0]["miss_distance_km"], abs=1e-3)
    # Earth-fixed positions at TCA keep the separation (the rotation is rigid)
    ea, eb = np.asarray(approaches[0]["ecef_a_km"]), np.asarray(approaches[0]["ecef_b_km"])
    assert np.linalg.norm(eb - ea) == pytest.approx(approaches[0]["miss_distance_km"], abs=1e-3)
    assert np.linalg.norm(ea) == pytest.approx(np.linalg.norm(pa.state(tca)[0][0]), abs=1e-3)

    track = out["tracks"]["objects"][0]
    assert len(out["tracks"]["times_utc"]) == len(track["lat_deg"]) == len(track["alt_km"]) == 361
    assert 500.0 < min(track["alt_km"]) and max(track["alt_km"]) < 4100.0  # perigee ~650 km, apogee ~3860 km
    assert max(abs(x) for x in track["lat_deg"]) < 35.0
    assert out["disclaimer"] == DISCLAIMER
    # the planes cross at ~0.1 deg, so the relative speed at the node is ~10 m/s: flagged as outside the 2-D model
    assert approaches[0]["relative_speed_km_s"] < 0.1
    assert len(out["warnings"]) == 1 and "short-encounter" in out["warnings"][0]


def test_screen_pair_warns_far_from_the_tle_epoch_and_validates_its_inputs():
    tle_a = parse_tle(f"{L1}\n{L2}")
    tle_b = parse_tle(f"{L1}\n{with_field(L2, 43, 51, f'{19.3264 + 40.0:8.4f}')}")  # same orbit, 40 deg ahead
    out = screen_pair(tle_a, tle_b, tle_a.epoch + timedelta(days=30), duration_h=1.0)
    age = [w for w in out["warnings"] if "TLE epoch" in w]
    assert len(age) == 2 and "30 days" in age[0]
    for bad in (0.0, 200.0):
        with pytest.raises(ValueError, match="duration"):
            screen_pair(tle_a, tle_b, tle_a.epoch, duration_h=bad)
    with pytest.raises(ValueError, match="identical"):
        screen_pair(tle_a, tle_a, tle_a.epoch)
    with pytest.raises(ValueError, match="relative velocity"):
        pc_from_states([7000.0, 0, 0], [0, 7.5, 0], np.eye(3), [7000.1, 0, 0], [0, 7.5, 0], np.eye(3), 0.01)


# ------------------------------------------------------------------------------------------------ orbit regimes


def test_orbit_regimes_from_tle_and_catalogue_altitudes():
    from orbital_engine.propagation import parse_tle
    from orbital_engine.regimes import orbit_from_altitudes, orbit_from_tle
    iss = orbit_from_tle(parse_tle(
        "ISS (ZARYA)\n"
        "1 25544U 98067A   26340.93944252  .00008972  00000+0  16631-3 0  9998\n"
        "2 25544  51.6298 165.1374 0007394 102.8447 257.3368 15.49758380598533"))
    assert iss["regime"] == "LEO" and 380 < iss["perigee_km"] < iss["apogee_km"] < 440
    assert 92 < iss["period_min"] < 94 and iss["inclination_deg"] == 51.63
    assert orbit_from_altitudes(20180, 20190, 717.97, 55.0)["regime"] == "MEO"        # GPS
    assert orbit_from_altitudes(35780, 35792, 1436.1, 0.05)["regime"] == "GEO"        # geostationary
    assert orbit_from_altitudes(600, 39700, 717.7, 63.4)["regime"] == "HEO"          # Molniya
    assert orbit_from_altitudes(250, 35800, 630.0, 27.0)["regime"] == "HEO"          # transfer orbit
    assert orbit_from_altitudes(1000, 1200, 107.0, 99.0)["regime"] == "LEO"
    assert orbit_from_altitudes(40000, 40100, 1730.0, 0.1)["regime"] == "Beyond GEO"


# ------------------------------------------------------------------------------------------------ live globe


def _copy(norad: int, name: str, inc: float) -> TLE:
    """Vanguard 1 under another catalogue number, in a plane tilted to ``inc``."""
    l1 = with_field(L1, 2, 7, f"{norad:05d}")
    l2 = with_field(with_field(L2, 2, 7, f"{norad:05d}"), 8, 16, f"{inc:8.4f}")
    return parse_tle(f"{l1}\n{l2}", name=name)


ISS_TLE = ("ISS (ZARYA)\n1 25544U 98067A   26340.93944252  .00008972  00000+0  16631-3 0  9998\n"
           "2 25544  51.6298 165.1374 0007394 102.8447 257.3368 15.49758380598533")


def test_satellite_set_positions_match_single_object_propagation():
    from orbital_engine.sky import SatelliteSet
    a, b = parse_tle(f"{L1}\n{L2}", name="A"), _copy(90005, "B", 34.2682 + 2.0)
    sats = SatelliteSet([a, b])
    times = np.datetime64(a.epoch.replace(tzinfo=None), "ns") + np.arange(4) * np.timedelta64(90, "s")
    pos = sats.positions_ecef(times)
    assert pos.shape == (4, 2, 3)
    jd_w, jd_f = julian_date_split(times)
    for j, tle in enumerate((a, b)):
        r, v = Propagator(tle).state(times)
        np.testing.assert_allclose(pos[:, j], teme_to_ecef(r, v, jd_w + jd_f)[0], atol=1e-6)
    assert sats.index == {5: 0, 90005: 1} and sats.orbits[0]["regime"] == "MEO"
    assert sats.median_epoch == pytest.approx(a.epoch, abs=timedelta(seconds=1))
    zero = with_field(with_field(L2, 2, 7, "90006"), 52, 63, f"{0.0:11.8f}")  # mean motion 0: unusable
    assert len(SatelliteSet([a, parse_tle(f"{with_field(L1, 2, 7, '90006')}\n{zero}")])) == 1


def test_sun_direction_and_earth_shadow():
    from orbital_engine.sky import shadow_margin_km, sun_direction, sunlit
    equinox, solstice = sun_direction([2451623.816, 2451716.575])  # 2000-03-20 07:35 and 2000-06-21 01:48 UTC
    assert np.degrees(np.arcsin(equinox[2])) == pytest.approx(0.0, abs=0.05)
    assert np.degrees(np.arctan2(equinox[1], equinox[0])) == pytest.approx(0.0, abs=0.05)
    assert np.degrees(np.arcsin(solstice[2])) == pytest.approx(23.44, abs=0.05)
    assert np.linalg.norm(solstice) == pytest.approx(1.0)
    pts = np.array([[7000, 0, 0], [-7000, 0, 0], [-7000, 6500, 0], [0, 7000, 0], [-42164, 0, 0]], float)
    assert sunlit(pts, [1.0, 0.0, 0.0]).tolist() == [True, False, True, True, False]
    # signed distance from the shadow's edge; continuous across the terminator plane ([0, 7000, 0])
    assert shadow_margin_km(pts, [1.0, 0.0, 0.0]) == pytest.approx([621.863, -6378.137, 121.863, 621.863, -6378.137])


def test_track_covers_one_orbit_with_altitude_speed_and_sunlight():
    from orbital_engine.regimes import orbit_from_tle
    from orbital_engine.sky import track
    tle = parse_tle(f"{L1}\n{L2}")
    tr = track(tle, tle.epoch, points=91)
    assert len(tr["ecef_km"]) == len(tr["alt_km"]) == len(tr["speed_km_s"]) == len(tr["sunlit"]) == 91
    assert tr["step_s"] * 90 == pytest.approx(orbit_from_tle(tle)["period_min"] * 60)
    radius = np.linalg.norm(np.asarray(tr["ecef_km"]), axis=1)
    assert radius[-1] == pytest.approx(radius[0], abs=20.0)  # one revolution later, back at the same radius
    assert 600 < min(tr["alt_km"]) < 700 and 3700 < max(tr["alt_km"]) < 3900  # perigee ~650 km, apogee ~3,860 km
    assert np.argmax(tr["speed_km_s"]) == np.argmin(radius)  # fastest at perigee
    _, v = Propagator(tle).state(tle.epoch)
    assert tr["speed_km_s"][0] == pytest.approx(np.linalg.norm(v[0]), abs=1e-4)
    assert set(tr["sunlit"]) <= {True, False}
    assert (np.array(tr["shadow_km"]) > 0).tolist() == tr["sunlit"]


def test_screen_against_a_catalogue_matches_the_pair_screen():
    from orbital_engine.sky import SatelliteSet, screen_against
    a = parse_tle(f"{L1}\n{L2}", name="VANGUARD 1")
    tilted, twin = _copy(90005, "TILTED", 34.2682 + 2.0), _copy(90006, "TWIN", 34.2682 + 0.1)
    sats = SatelliteSet([a, tilted, twin, parse_tle(ISS_TLE)])
    start = a.epoch - timedelta(minutes=30)
    out = screen_against(sats, a, start, hours=6)
    json.dumps(out, default=str)
    assert out["candidates"] == 2 and out["catalogue_size"] == 4  # the ISS never reaches Vanguard's altitudes
    assert [f["name"] for f in out["flying_together"]] == ["TWIN"]  # ~10 m/s apart: moving together
    ref = screen_pair(a, tilted, start, duration_h=6.0, max_results=5)["approaches"]
    got = out["approaches"]
    assert len(got) == len(ref) == 5  # one per node crossing
    assert out["found"] == 5 and out["complete"]
    capped = screen_against(sats, a, start, hours=6, max_results=2)
    assert len(capped["approaches"]) == 2 and capped["found"] == 5  # the list is capped, the count is not
    for g, r in zip(got, ref):
        assert g["name"] == "TILTED"
        assert g["miss_distance_km"] == pytest.approx(r["miss_distance_km"], abs=1e-3)
        assert abs((g["tca_utc"] - datetime.fromisoformat(r["tca_utc"])).total_seconds()) < 0.01
        assert 0.0 <= g["pc_assumed_covariance"] <= 1.0
    assert len(screen_against(sats, a, start, hours=6, report_km=2.0)["approaches"]) == 2
    with pytest.raises(ValueError):
        screen_against(sats, a, start, hours=0)
