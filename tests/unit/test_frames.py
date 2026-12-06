"""Reference-frame conversions: WGS84, GMST, TEME to ECEF, look angles.

Reference values are published worked examples:

- Vallado, *Fundamentals of Astrodynamics and Applications*, Example 3-5
  (GMST) and Example 7-1 (site vector).
- Vallado, Crawford, Hujsak and Kelso, "Revisiting Spacetrack Report #3",
  AIAA 2006-6753, TEME to PEF example (2004-04-06 07:51:28.386009 UTC,
  UT1 - UTC = -0.4399619 s).
"""

from __future__ import annotations

import importlib.util
import math

import numpy as np
import pytest

from opensatcom.core.models import Terminal
from opensatcom.geometry.frames import (
    WGS84_A_M,
    WGS84_B_M,
    geodetic_to_ecef,
    gmst_rad,
    julian_date,
    look_angles,
    teme_to_ecef,
)


class TestWGS84:
    def test_equator_prime_meridian(self) -> None:
        r = geodetic_to_ecef(0.0, 0.0, 0.0)
        assert r == pytest.approx([WGS84_A_M, 0.0, 0.0], abs=1e-6)

    def test_north_pole_is_semi_minor_axis(self) -> None:
        r = geodetic_to_ecef(90.0, 0.0, 0.0)
        assert r[2] == pytest.approx(6_356_752.314245, abs=1e-3)
        assert WGS84_B_M == pytest.approx(6_356_752.314245, abs=1e-3)

    def test_surface_point_lies_on_ellipsoid_with_geodetic_normal(self) -> None:
        lat, lon = 39.007, -104.883
        x, y, z = geodetic_to_ecef(lat, lon, 0.0)
        p = math.hypot(x, y)
        assert (p / WGS84_A_M) ** 2 + (z / WGS84_B_M) ** 2 == pytest.approx(1.0, abs=1e-12)
        # The ellipsoid normal at (p, z) has slope a^2 z / (b^2 p) = tan(lat).
        lat_normal = math.degrees(math.atan2(WGS84_A_M**2 * z, WGS84_B_M**2 * p))
        assert lat_normal == pytest.approx(lat, abs=1e-9)
        assert math.degrees(math.atan2(y, x)) == pytest.approx(lon, abs=1e-9)

    def test_height_is_along_the_normal(self) -> None:
        lat, lon = 39.007, -104.883
        delta = geodetic_to_ecef(lat, lon, 2194.56) - geodetic_to_ecef(lat, lon, 0.0)
        up = np.array([
            math.cos(math.radians(lat)) * math.cos(math.radians(lon)),
            math.cos(math.radians(lat)) * math.sin(math.radians(lon)),
            math.sin(math.radians(lat)),
        ])
        assert delta == pytest.approx(2194.56 * up, abs=1e-6)


class TestGMST:
    def test_vallado_example_3_5(self) -> None:
        # 1992 August 20, 12:14 UT1 -> GMST = 152.578787810 deg
        jd, fr = julian_date(1992, 8, 20, 12, 14, 0.0)
        assert jd + fr == pytest.approx(2448855.009722, abs=1e-6)
        assert math.degrees(gmst_rad(jd, fr)) == pytest.approx(152.578787810, abs=1e-8)

    def test_split_julian_date_matches_whole(self) -> None:
        assert gmst_rad(2448855.0, 0.009722) == pytest.approx(gmst_rad(2448855.009722), abs=1e-9)


class TestTEMEtoECEF:
    R_TEME_KM = np.array([5094.18016210, 6127.64465950, 6380.34453270])
    V_TEME_KMS = np.array([-4.746131487, 0.785818041, 5.531931288])
    R_PEF_KM = np.array([-1033.47503130, 7901.30558560, 6380.34453270])
    V_PEF_KMS = np.array([-3.2256327470, -2.8724425110, 5.5319312880])

    def _jd_ut1(self) -> tuple[float, float]:
        # 2004-04-06 07:51:28.386009 UTC with UT1 - UTC = -0.4399619 s
        return julian_date(2004, 4, 6, 7, 51, 28.386009 - 0.4399619)

    def test_position_matches_vallado_2006(self) -> None:
        jd, fr = self._jd_ut1()
        r_ecef, _ = teme_to_ecef(self.R_TEME_KM * 1e3, self.V_TEME_KMS * 1e3, jd, fr)
        assert np.linalg.norm(r_ecef - self.R_PEF_KM * 1e3) < 1.0

    def test_velocity_matches_vallado_2006(self) -> None:
        jd, fr = self._jd_ut1()
        _, v_ecef = teme_to_ecef(self.R_TEME_KM * 1e3, self.V_TEME_KMS * 1e3, jd, fr)
        assert np.linalg.norm(v_ecef - self.V_PEF_KMS * 1e3) < 1e-3

    def test_vectorized_over_epochs(self) -> None:
        jd, fr = self._jd_ut1()
        r = np.tile(self.R_TEME_KM * 1e3, (3, 1))
        v = np.tile(self.V_TEME_KMS * 1e3, (3, 1))
        r_ecef, v_ecef = teme_to_ecef(r, v, np.full(3, jd), np.full(3, fr))
        assert r_ecef.shape == (3, 3) and v_ecef.shape == (3, 3)
        assert np.linalg.norm(r_ecef[1] - self.R_PEF_KM * 1e3) < 1.0


class TestLookAngles:
    def test_point_above_station_is_zenith(self) -> None:
        station = (45.0, 10.0, 100.0)
        target = geodetic_to_ecef(45.0, 10.0, 500_000.0)
        az, el, rng = look_angles(target, *station)
        assert el == pytest.approx(90.0, abs=1e-6)
        assert rng == pytest.approx(499_900.0, abs=1e-3)

    def test_due_east_on_horizon(self) -> None:
        station_ecef = geodetic_to_ecef(0.0, 0.0, 0.0)
        target = station_ecef + np.array([0.0, 1000e3, 0.0])
        az, el, rng = look_angles(target, 0.0, 0.0, 0.0)
        assert az == pytest.approx(90.0, abs=1e-9)
        assert el == pytest.approx(0.0, abs=1e-9)
        assert rng == pytest.approx(1000e3)

    def test_geo_from_mid_latitude(self) -> None:
        # GEO at the station's longitude: due south, elevation ~ 45 deg at 38 N.
        geo = np.array([42_164_000.0, 0.0, 0.0])
        az, el, rng = look_angles(geo, 38.0, 0.0, 0.0)
        assert az == pytest.approx(180.0, abs=1e-6)
        assert 45.0 < el < 47.0
        assert 37_000e3 < rng < 38_000e3


def _tle_checksum(line: str) -> int:
    total = 0
    for ch in line[:68]:
        if ch.isdigit():
            total += int(ch)
        elif ch == "-":
            total += 1
    return total % 10


def _geo_tle() -> tuple[str, str]:
    """Near-circular equatorial GEO TLE with valid checksums."""
    l1 = "1 99999U 24001A   24001.50000000  .00000000  00000-0  00000-0 0  999"
    l2 = "2 99999   0.0100 100.0000 0001000 200.0000 300.0000  1.00273791    1"
    return l1 + str(_tle_checksum(l1)), l2 + str(_tle_checksum(l2))


@pytest.mark.skipif(importlib.util.find_spec("sgp4") is None, reason="sgp4 not installed")
class TestSGP4ProviderFrames:
    def test_geo_look_angles_constant_over_a_day(self) -> None:
        from opensatcom.geometry.sgp4_provider import SGP4TrajectoryProvider

        l1, l2 = _geo_tle()
        gs = Terminal("GS", 40.0, -100.0, 0.0)
        provider = SGP4TrajectoryProvider(l1, l2, gs)
        traj, doppler = provider.compute_pass(0.0, 86400.0, 600.0, f_hz=12e9)
        pd = traj.pass_data
        # A GEO satellite is fixed in the Earth frame. In TEME it circles once a day.
        assert np.ptp(pd.elev_deg) < 0.2
        assert np.ptp(pd.range_m) / np.mean(pd.range_m) < 1e-3
        assert np.max(np.abs(doppler)) < 100.0

    def test_geo_states_fixed_in_earth_frame(self) -> None:
        from opensatcom.geometry.sgp4_provider import SGP4TrajectoryProvider

        l1, l2 = _geo_tle()
        provider = SGP4TrajectoryProvider(l1, l2, Terminal("GS", 0.0, 0.0, 0.0))
        states = provider.states_ecef(0.0, 86400.0, 3600.0)
        r = np.array([s.r_m for s in states])
        assert np.max(np.linalg.norm(r - r[0], axis=1)) < 50e3
        assert all(s.v_mps is not None and np.linalg.norm(s.v_mps) < 5.0 for s in states)

    def test_iss_range_rate_consistent_with_range(self) -> None:
        """Doppler must equal -f/c times the numerical derivative of range."""
        from opensatcom.geometry.sgp4_provider import SGP4TrajectoryProvider

        l1 = "1 25544U 98067A   24001.50000000  .00016717  00000-0  10270-3 0  9006"
        l2 = "2 25544  51.6400 208.9163 0006703  30.4680 329.6720 15.49560927999999"
        provider = SGP4TrajectoryProvider(l1, l2, Terminal("GS", 38.0, -77.0, 0.0))
        f_hz = 2e9
        traj, doppler = provider.compute_pass(0.0, 5400.0, 1.0, f_hz=f_hz)
        rng = traj.pass_data.range_m
        rate = np.gradient(rng, 1.0)
        expected = -f_hz * rate / 299_792_458.0
        assert np.max(np.abs(doppler[1:-1] - expected[1:-1])) < 20.0
