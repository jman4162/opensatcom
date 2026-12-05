"""ITU-R P.676-10 Annex 2 gaseous attenuation, P.618-13 scintillation, 2.5 combination."""

from __future__ import annotations

import math

import pytest

from opensatcom.core.models import PropagationConditions
from opensatcom.propagation.composite import CompositePropagation
from opensatcom.propagation.fspl import FreeSpacePropagation
from opensatcom.propagation.gas import (
    GaseousAbsorptionP676,
    equivalent_heights_km,
    specific_attenuation_dry_db_per_km,
    specific_attenuation_wet_db_per_km,
)
from opensatcom.propagation.rain import RainAttenuationP618
from opensatcom.propagation.scintillation import ScintillationLoss

STD = {"pressure_hpa": 1013.25, "temperature_k": 288.15}


class TestP676Annex2:
    def test_water_vapour_line_at_22ghz(self) -> None:
        # Hand calculation of the 22.235 GHz line term at rho = 7.5 g/m^3.
        gw = specific_attenuation_wet_db_per_km(22.235, 7.5, **STD)
        assert gw == pytest.approx(0.179, abs=0.005)

    @pytest.mark.parametrize("f_ghz,expected", [(10.0, 0.0079), (20.0, 0.0113)])
    def test_dry_air(self, f_ghz: float, expected: float) -> None:
        assert specific_attenuation_dry_db_per_km(f_ghz, **STD) == pytest.approx(
            expected, rel=0.03
        )

    def test_oxygen_complex_near_60ghz_dominates(self) -> None:
        assert specific_attenuation_dry_db_per_km(60.0, **STD) > 10.0
        assert specific_attenuation_dry_db_per_km(60.0, **STD) > 100 * (
            specific_attenuation_dry_db_per_km(20.0, **STD)
        )

    def test_equivalent_heights_standard_atmosphere(self) -> None:
        h_o, h_w = equivalent_heights_km(20.0, 1013.25)
        assert 5.0 < h_o < 6.5
        assert 1.6 < h_w < 2.2

    def test_agrees_with_p676_13_line_by_line_at_28ghz(self) -> None:
        # ITU-Rpy validation value for P.676-13 exact: 28 GHz, el 30 deg,
        # rho 7.5, dry pressure 1013.25 hPa, 288.15 K -> 0.47081 dB.
        model = GaseousAbsorptionP676(7.5, pressure_hpa=1013.25 + 7.5 * 288.15 / 216.7)
        a = model.total_path_loss_db(28e9, 30.0, 0.0, PropagationConditions())
        assert a == pytest.approx(0.4708, rel=0.10)

    def test_agrees_with_p676_13_approx_at_38ghz(self) -> None:
        # ITU validation: 38.5 GHz, el 45, P 988.33 hPa, 295.15 K, rho 14.0 -> 0.6724 dB.
        rho, temp = 13.998103358274586, 295.15
        model = GaseousAbsorptionP676(
            rho, pressure_hpa=988.3342860812425 + rho * temp / 216.7, temperature_k=temp
        )
        a = model.total_path_loss_db(38.5e9, 45.0, 0.0, PropagationConditions())
        assert a == pytest.approx(0.6724, rel=0.10)

    def test_low_elevation_is_finite_and_below_flat_earth(self) -> None:
        model = GaseousAbsorptionP676()
        cond = PropagationConditions()
        a2 = model.total_path_loss_db(20e9, 2.0, 0.0, cond)
        zenith = model.total_path_loss_db(20e9, 90.0, 0.0, cond)
        assert math.isfinite(a2)
        assert zenith < a2 < zenith / math.sin(math.radians(2.0))

    def test_nearly_continuous_at_five_degrees(self) -> None:
        # The Recommendation switches from the curved-Earth to the cosecant
        # form at 5 deg; the two differ by about 3.5 % there.
        model = GaseousAbsorptionP676()
        cond = PropagationConditions()
        below = model.total_path_loss_db(20e9, 4.999, 0.0, cond)
        above = model.total_path_loss_db(20e9, 5.001, 0.0, cond)
        assert below < above
        assert below == pytest.approx(above, rel=0.05)


class TestP618Scintillation:
    def test_hand_worked_example(self) -> None:
        """20 GHz, 30 deg, D = 1 m, eta = 0.5, N_wet = 50, p = 0.1 %.

        sigma_ref = 8.6e-3 dB, L = 1999.5 m, x = 0.00610, g = 0.9694,
        sigma = 0.1099 dB, a(0.1) = 4.843 -> A_s = 0.532 dB.
        """
        model = ScintillationLoss(
            availability_target=0.999,
            antenna_diameter_m=1.0,
            antenna_efficiency=0.5,
            wet_refractivity=50.0,
        )
        a = model.total_path_loss_db(20e9, 30.0, 0.0, PropagationConditions())
        assert a == pytest.approx(0.5325, abs=0.002)

    def test_large_aperture_averages_out(self) -> None:
        small = ScintillationLoss(antenna_diameter_m=0.5)
        large = ScintillationLoss(antenna_diameter_m=10.0)
        cond = PropagationConditions()
        assert large.total_path_loss_db(30e9, 10.0, 0.0, cond) < small.total_path_loss_db(
            30e9, 10.0, 0.0, cond
        )

    def test_wetter_climate_scintillates_more(self) -> None:
        cond = PropagationConditions()
        dry = ScintillationLoss(wet_refractivity=20.0).total_path_loss_db(20e9, 20.0, 0.0, cond)
        wet = ScintillationLoss(wet_refractivity=120.0).total_path_loss_db(20e9, 20.0, 0.0, cond)
        assert wet > dry


class TestCompositeCombination:
    def test_rain_and_scintillation_combine_root_sum_square(self) -> None:
        cond = PropagationConditions(station_lat_deg=40.0, station_alt_m=0.0)
        fspl = FreeSpacePropagation()
        gas = GaseousAbsorptionP676()
        rain = RainAttenuationP618(availability_target=0.999, rain_rate_mm_per_hr=42.0)
        scint = ScintillationLoss(availability_target=0.999)
        comp = CompositePropagation([fspl, gas, rain, scint])
        args = (20e9, 30.0, 38_000e3, cond)
        parts = comp.per_component_losses_db(*args)
        expected = (
            parts["fspl_db"]
            + parts["gaseous_absorption_db"]
            + math.hypot(parts["rain_attenuation_db"], parts["scintillation_db"])
        )
        assert comp.total_path_loss_db(*args) == pytest.approx(expected)
        assert comp.total_path_loss_db(*args) < sum(parts.values())

    def test_without_rain_scintillation_adds_directly(self) -> None:
        cond = PropagationConditions()
        comp = CompositePropagation([FreeSpacePropagation(), ScintillationLoss()])
        parts = comp.per_component_losses_db(12e9, 20.0, 38_000e3, cond)
        assert comp.total_path_loss_db(12e9, 20.0, 38_000e3, cond) == pytest.approx(
            sum(parts.values())
        )
