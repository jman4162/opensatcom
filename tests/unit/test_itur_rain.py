"""ITU-R P.838-3 coefficients, P.839-2 rain height and P.618-13 rain fades."""

from __future__ import annotations

import math

import pytest

from opensatcom.core.models import PropagationConditions
from opensatcom.propagation.rain import (
    P837_R001_MM_PER_HR,
    RainAttenuationP618,
    p838_coefficients,
    rain_height_km,
    rain_specific_attenuation_coefficients,
)


class TestP838:
    # (f_GHz, kH, alphaH, kV, alphaV) from the P.838-3 coefficient table.
    TABLE = [
        (10.0, 0.01217, 1.2571, 0.01129, 1.2156),
        (12.0, 0.02386, 1.1825, 0.02455, 1.1216),
        (20.0, 0.09164, 1.0568, 0.09611, 0.9847),
        (30.0, 0.2403, 0.9485, 0.2291, 0.9129),
    ]

    @pytest.mark.parametrize("f_ghz,kh,ah,kv,av", TABLE)
    def test_matches_recommendation_table(
        self, f_ghz: float, kh: float, ah: float, kv: float, av: float
    ) -> None:
        got = p838_coefficients(f_ghz)
        assert got[0] == pytest.approx(kh, rel=2e-3)
        assert got[1] == pytest.approx(ah, abs=2e-3)
        assert got[2] == pytest.approx(kv, rel=2e-3)
        assert got[3] == pytest.approx(av, abs=2e-3)

    def test_circular_polarization_averages_k(self) -> None:
        kh, ah, kv, av = p838_coefficients(20.0)
        for elev in (5.0, 30.0, 89.0):
            k, alpha = rain_specific_attenuation_coefficients(20.0, elev, 45.0)
            assert k == pytest.approx((kh + kv) / 2.0)
            assert alpha == pytest.approx((kh * ah + kv * av) / (kh + kv))

    def test_horizontal_polarization_on_horizontal_path(self) -> None:
        kh, ah, _, _ = p838_coefficients(12.0)
        k, alpha = rain_specific_attenuation_coefficients(12.0, 0.0, 0.0)
        assert k == pytest.approx(kh)
        assert alpha == pytest.approx(ah)

    def test_out_of_range_frequency_rejected(self) -> None:
        with pytest.raises(ValueError):
            p838_coefficients(0.5)


class TestRainHeight:
    @pytest.mark.parametrize(
        "lat,expected",
        [(45.0, 5.0 - 0.075 * 22.0 + 0.36), (0.0, 5.36), (-30.0, 4.46), (-80.0, 0.36)],
    )
    def test_p839_2_formula(self, lat: float, expected: float) -> None:
        assert rain_height_km(lat) == pytest.approx(expected)


class TestP618Rain:
    def _model(self, **kw: float | str | None) -> RainAttenuationP618:
        args: dict = {"station_lat_deg": 40.0, "station_alt_m": 0.0}
        args.update(kw)
        return RainAttenuationP618(**args)

    def test_worked_example_ka_band(self) -> None:
        """20 GHz, 30 deg, R0.01 = 42 mm/h (zone K), 40 N, sea level, circular.

        Hand calculation (P.618-13 steps 1-10): gamma_R = 4.25 dB/km,
        h_R = 4.085 km, L_G = 7.075 km, r001 = 0.634, L_R = 5.18 km,
        v001 = 1.065, A0.01 = 23.5 dB and A0.1 = 8.6 dB.
        """
        m = self._model(rain_rate_mm_per_hr=42.0, availability_target=0.9999)
        a001 = m.total_path_loss_db(20e9, 30.0, 0.0, PropagationConditions())
        assert a001 == pytest.approx(23.5, abs=0.15)
        m.availability_target = 0.999
        a01 = m.total_path_loss_db(20e9, 30.0, 0.0, PropagationConditions())
        assert a01 == pytest.approx(8.6, abs=0.15)

    def test_climate_region_supplies_r001(self) -> None:
        by_region = self._model(climate_region="K", availability_target=0.9999)
        by_rate = self._model(rain_rate_mm_per_hr=42.0, availability_target=0.9999)
        cond = PropagationConditions()
        assert P837_R001_MM_PER_HR["K"] == 42.0
        assert by_region.total_path_loss_db(20e9, 30.0, 0.0, cond) == pytest.approx(
            by_rate.total_path_loss_db(20e9, 30.0, 0.0, cond)
        )

    def test_climate_region_from_conditions_overrides_constructor_rate(self) -> None:
        m = self._model(rain_rate_mm_per_hr=25.0, availability_target=0.9999)
        region_n = self._model(
            rain_rate_mm_per_hr=P837_R001_MM_PER_HR["N"], availability_target=0.9999
        )
        got = m.total_path_loss_db(20e9, 30.0, 0.0, PropagationConditions(climate_region="N"))
        assert got == pytest.approx(
            region_n.total_path_loss_db(20e9, 30.0, 0.0, PropagationConditions())
        )

    def test_availability_from_conditions_overrides_constructor(self) -> None:
        m = self._model(rain_rate_mm_per_hr=42.0, availability_target=0.99)
        default = m.total_path_loss_db(20e9, 30.0, 0.0, PropagationConditions())
        stricter = m.total_path_loss_db(
            20e9, 30.0, 0.0, PropagationConditions(availability_target=0.9999)
        )
        assert stricter > default

    def test_fade_grows_as_exceedance_shrinks(self) -> None:
        cond = PropagationConditions()
        fades = [
            self._model(rain_rate_mm_per_hr=42.0, availability_target=a).total_path_loss_db(
                20e9, 30.0, 0.0, cond
            )
            for a in (0.95, 0.99, 0.999, 0.9999, 0.99999)
        ]
        assert all(b > a for a, b in zip(fades, fades[1:], strict=False))

    def test_station_and_tilt_from_conditions(self) -> None:
        m = RainAttenuationP618(rain_rate_mm_per_hr=42.0, availability_target=0.9999)
        north = m.total_path_loss_db(
            20e9, 30.0, 0.0, PropagationConditions(station_lat_deg=60.0, station_alt_m=0.0)
        )
        tropic = m.total_path_loss_db(
            20e9, 30.0, 0.0, PropagationConditions(station_lat_deg=10.0, station_alt_m=0.0)
        )
        # A higher rain height at low latitude lengthens the path through rain.
        assert tropic > north

    def test_station_above_rain_height_has_no_rain_fade(self) -> None:
        m = self._model(rain_rate_mm_per_hr=42.0, station_lat_deg=70.0, station_alt_m=3000.0)
        assert m.total_path_loss_db(20e9, 30.0, 0.0, PropagationConditions()) == 0.0

    def test_low_elevation_branch_is_finite(self) -> None:
        m = self._model(rain_rate_mm_per_hr=42.0)
        a = m.total_path_loss_db(20e9, 2.0, 0.0, PropagationConditions())
        assert math.isfinite(a) and a > 0.0

    def test_unknown_climate_region_rejected(self) -> None:
        with pytest.raises(ValueError, match="climate region"):
            RainAttenuationP618(climate_region="Z")
