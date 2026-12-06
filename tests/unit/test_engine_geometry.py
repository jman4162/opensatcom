"""Link-engine geometry: antenna-frame angles at each end, positions, metrics."""

from __future__ import annotations

import math
import warnings
from dataclasses import replace

import numpy as np
import pytest

from opensatcom.antenna.cosine import CosineRolloffAntenna
from opensatcom.antenna.parametric import ParametricAntenna
from opensatcom.core.constants import EARTH_RADIUS_M
from opensatcom.core.models import (
    AntennaPointing,
    LinkInputs,
    ModCod,
    PropagationConditions,
    RFChainModel,
    Scenario,
    Terminal,
)
from opensatcom.geometry.frames import geodetic_to_ecef, look_angles
from opensatcom.geometry.slant import slant_range_m
from opensatcom.link.engine import DefaultLinkEngine
from opensatcom.link.geometry import off_nadir_deg, terminal_look_angles
from opensatcom.propagation.fspl import FreeSpacePropagation

GEO_ALT = 35_786_000.0


def _geo_downlink(
    sat_antenna: object, ground_antenna: object, ground: Terminal | None = None
) -> LinkInputs:
    ground = ground or Terminal("gs", 0.0, 0.0, 0.0, system_noise_temp_k=150.0)
    return LinkInputs(
        tx_terminal=Terminal("geo", 0.0, 0.0, GEO_ALT),
        rx_terminal=ground,
        scenario=Scenario("dl", "downlink", 12e9, 36e6, "RHCP", "ebn0_db", 0.0),
        tx_antenna=sat_antenna,  # type: ignore[arg-type]
        rx_antenna=ground_antenna,  # type: ignore[arg-type]
        propagation=FreeSpacePropagation(),
        rf_chain=RFChainModel(100.0, 0.0, 150.0),
    )


def _gain(out: object, key: str) -> float:
    breakdown = out.breakdown  # type: ignore[attr-defined]
    assert breakdown is not None
    return float(breakdown[key])


class TestOffNadir:
    def test_geo_at_30_degrees(self) -> None:
        rng = slant_range_m(0.0, GEO_ALT, 30.0)
        expected = math.degrees(
            math.asin(EARTH_RADIUS_M * math.cos(math.radians(30.0)) / (EARTH_RADIUS_M + GEO_ALT))
        )
        assert off_nadir_deg(30.0, rng, 0.0) == pytest.approx(expected, abs=1e-9)
        assert expected == pytest.approx(7.52, abs=0.01)

    def test_zenith_user_is_on_nadir(self) -> None:
        assert off_nadir_deg(90.0, GEO_ALT, 0.0) == pytest.approx(0.0, abs=1e-9)


class TestAntennaAnglesPerEnd:
    def test_satellite_antenna_sees_off_nadir_angle(self) -> None:
        sat = CosineRolloffAntenna(peak_gain_dbi=40.0, theta_3db_deg=10.0)
        li = _geo_downlink(sat, ParametricAntenna(40.0))
        rng = slant_range_m(0.0, GEO_ALT, 30.0)
        out = DefaultLinkEngine().evaluate_snapshot(30.0, 0.0, rng, li, PropagationConditions())
        eta = off_nadir_deg(30.0, rng, 0.0)
        assert _gain(out, "tx_antenna_gain_dbi") == pytest.approx(40.0 - 12.0 * (eta / 10.0) ** 2)

    def test_uplink_rx_satellite_antenna_sees_off_nadir_angle(self) -> None:
        sat = CosineRolloffAntenna(peak_gain_dbi=40.0, theta_3db_deg=10.0)
        dl = _geo_downlink(ParametricAntenna(40.0), sat)
        ul = replace(
            dl,
            tx_terminal=dl.rx_terminal,
            rx_terminal=replace(dl.tx_terminal, system_noise_temp_k=500.0),
            rf_chain=RFChainModel(100.0, 0.0, 500.0),
            tx_antenna=ParametricAntenna(40.0),
            rx_antenna=sat,
            scenario=replace(dl.scenario, direction="uplink"),
        )
        rng = slant_range_m(0.0, GEO_ALT, 30.0)
        out = DefaultLinkEngine().evaluate_snapshot(30.0, 0.0, rng, ul, PropagationConditions())
        eta = off_nadir_deg(30.0, rng, 0.0)
        assert _gain(out, "rx_antenna_gain_dbi") == pytest.approx(40.0 - 12.0 * (eta / 10.0) ** 2)

    def test_ground_antenna_tracks_by_default(self) -> None:
        ground = CosineRolloffAntenna(peak_gain_dbi=45.0, theta_3db_deg=1.0)
        li = _geo_downlink(ParametricAntenna(40.0), ground)
        rng = slant_range_m(0.0, GEO_ALT, 20.0)
        out = DefaultLinkEngine().evaluate_snapshot(20.0, 123.0, rng, li, PropagationConditions())
        assert _gain(out, "rx_antenna_gain_dbi") == pytest.approx(45.0)

    def test_fixed_ground_pointing(self) -> None:
        ground = CosineRolloffAntenna(peak_gain_dbi=30.0, theta_3db_deg=20.0)
        li = replace(
            _geo_downlink(ParametricAntenna(40.0), ground),
            rx_pointing=AntennaPointing("fixed", boresight_az_deg=180.0, boresight_el_deg=45.0),
        )
        rng = slant_range_m(0.0, GEO_ALT, 30.0)
        out = DefaultLinkEngine().evaluate_snapshot(30.0, 180.0, rng, li, PropagationConditions())
        assert _gain(out, "rx_antenna_gain_dbi") == pytest.approx(30.0 - 12.0 * (15.0 / 20.0) ** 2)

    def test_nadir_pointing_on_ground_rejected(self) -> None:
        li = replace(
            _geo_downlink(ParametricAntenna(40.0), ParametricAntenna(40.0)),
            rx_pointing=AntennaPointing("nadir"),
        )
        with pytest.raises(ValueError, match="nadir"):
            DefaultLinkEngine().evaluate_snapshot(
                30.0, 0.0, slant_range_m(0.0, GEO_ALT, 30.0), li, PropagationConditions()
            )

    def test_nadir_array_on_geo_serves_zenith_user_at_peak(self) -> None:
        """Review probe: 16x16 nadir array on GEO, zenith user: 29.05 dBi, not -83 dBi."""
        pytest.importorskip("phased_array")
        from opensatcom.antenna.pam import PamArrayAntenna

        array = PamArrayAntenna(16, 16, 0.5, 0.5, steering=(0.0, 0.0))
        li = _geo_downlink(array, ParametricAntenna(40.0))
        out = DefaultLinkEngine().evaluate_snapshot(90.0, 0.0, GEO_ALT, li, PropagationConditions())
        assert _gain(out, "tx_antenna_gain_dbi") == pytest.approx(29.05, abs=0.05)


class TestTerminalGeometry:
    def test_look_angles_from_positions(self) -> None:
        ground = Terminal("dc", 38.9, -77.0, 0.0, system_noise_temp_k=150.0)
        li = replace(
            _geo_downlink(ParametricAntenna(40.0), ParametricAntenna(40.0), ground),
            tx_terminal=Terminal("geo", 0.0, -77.0, GEO_ALT),
        )
        el, az, rng = terminal_look_angles(li)
        az_ref, el_ref, rng_ref = look_angles(
            geodetic_to_ecef(0.0, -77.0, GEO_ALT), 38.9, -77.0, 0.0
        )
        assert (el, az, rng) == pytest.approx((el_ref, az_ref, rng_ref))
        assert az == pytest.approx(180.0, abs=1e-6)
        assert 44.0 < el < 46.0

    def test_readme_quickstart_geometry_is_low_elevation(self) -> None:
        ground = Terminal("dc", 38.9, -77.0, 0.0, system_noise_temp_k=150.0)
        li = replace(
            _geo_downlink(ParametricAntenna(40.0), ParametricAntenna(40.0), ground),
            tx_terminal=Terminal("geo", 0.0, 0.0, GEO_ALT),
        )
        el, _, _ = terminal_look_angles(li)
        assert 0.5 < el < 3.0

    def test_evaluate_terminals_matches_snapshot(self) -> None:
        ground = Terminal("dc", 38.9, -77.0, 0.0, system_noise_temp_k=150.0)
        li = replace(
            _geo_downlink(ParametricAntenna(40.0), ParametricAntenna(40.0), ground),
            tx_terminal=Terminal("geo", 0.0, -90.0, GEO_ALT),
        )
        engine = DefaultLinkEngine()
        el, az, rng = terminal_look_angles(li)
        direct = engine.evaluate_snapshot(el, az, rng, li, PropagationConditions())
        assert engine.evaluate_terminals(li, PropagationConditions()).cn0_dbhz == pytest.approx(
            direct.cn0_dbhz
        )

    def test_space_terminal_below_horizon_rejected(self) -> None:
        ground = Terminal("dc", 38.9, -77.0, 0.0, system_noise_temp_k=150.0)
        li = replace(
            _geo_downlink(ParametricAntenna(40.0), ParametricAntenna(40.0), ground),
            tx_terminal=Terminal("geo", 0.0, 100.0, GEO_ALT),
        )
        with pytest.raises(ValueError, match="below the horizon"):
            DefaultLinkEngine().evaluate_terminals(li, PropagationConditions())


class TestUplinkRange:
    def test_slant_range_rejects_swapped_altitudes(self) -> None:
        with pytest.raises(ValueError, match="ground"):
            slant_range_m(GEO_ALT, 0.0, 30.0)


class TestScenarioValidation:
    @pytest.mark.parametrize(
        "field,value",
        [("polarization", "X"), ("required_metric", "snr"), ("direction", "sideways")],
    )
    def test_unknown_values_rejected(self, field: str, value: str) -> None:
        args = dict(
            name="s",
            direction="downlink",
            freq_hz=12e9,
            bandwidth_hz=36e6,
            polarization="RHCP",
            required_metric="ebn0_db",
            required_value=0.0,
        )
        args[field] = value
        with pytest.raises(ValueError, match=field):
            Scenario(**args)  # type: ignore[arg-type]


class TestMetrics:
    def test_data_rate_sets_ebn0(self) -> None:
        li = _geo_downlink(ParametricAntenna(40.0), ParametricAntenna(40.0))
        li = replace(li, scenario=replace(li.scenario, data_rate_bps=10e6))
        out = DefaultLinkEngine().evaluate_snapshot(
            45.0, 0.0, 37_000e3, li, PropagationConditions()
        )
        assert out.ebn0_db == pytest.approx(out.cn0_dbhz - 70.0)

    def test_throughput_requirement_margin_is_a_ratio(self) -> None:
        from opensatcom.modem import HysteresisACMPolicy, ModemModel
        from opensatcom.modem.curves import TablePerformanceCurve

        mc = [ModCod("QPSK-1/2", 2.0, 0.5, rolloff=0.2)]
        curves = {"QPSK-1/2": TablePerformanceCurve([(-5.0, 0.5), (1.0, 1e-9)])}
        modem = ModemModel(mc, curves, 1e-7, HysteresisACMPolicy(mc, curves, 1e-7))
        li = _geo_downlink(ParametricAntenna(40.0), ParametricAntenna(40.0))
        li = replace(
            li,
            modem=modem,
            scenario=replace(li.scenario, required_metric="throughput_mbps", required_value=15.0),
        )
        out = DefaultLinkEngine().evaluate_snapshot(
            45.0, 0.0, 37_000e3, li, PropagationConditions()
        )
        assert out.throughput_mbps == pytest.approx(30.0, rel=1e-6)
        assert out.margin_db == pytest.approx(10.0 * math.log10(30.0 / 15.0))

    def test_throughput_requirement_needs_modem(self) -> None:
        li = _geo_downlink(ParametricAntenna(40.0), ParametricAntenna(40.0))
        li = replace(
            li,
            scenario=replace(li.scenario, required_metric="throughput_mbps", required_value=10.0),
        )
        with pytest.raises(ValueError, match="modem"):
            DefaultLinkEngine().evaluate_snapshot(45.0, 0.0, 37_000e3, li, PropagationConditions())

    def test_conflicting_noise_temperatures_warn(self) -> None:
        li = _geo_downlink(ParametricAntenna(40.0), ParametricAntenna(40.0))
        li = replace(li, rf_chain=RFChainModel(100.0, 0.0, 300.0))
        with pytest.warns(UserWarning, match="system_noise_temp_k"):
            out = DefaultLinkEngine().evaluate_snapshot(
                45.0, 0.0, 37_000e3, li, PropagationConditions()
            )
        assert _gain(out, "rx_system_temp_k") == 150.0

    def test_matching_noise_temperatures_are_silent(self) -> None:
        li = _geo_downlink(ParametricAntenna(40.0), ParametricAntenna(40.0))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            DefaultLinkEngine().evaluate_snapshot(45.0, 0.0, 37_000e3, li, PropagationConditions())

    def test_zero_rf_noise_temperature_placeholder_is_silent(self) -> None:
        li = _geo_downlink(ParametricAntenna(40.0), ParametricAntenna(40.0))
        li = replace(li, rf_chain=RFChainModel(100.0, 0.0, 0.0))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = DefaultLinkEngine().evaluate_snapshot(
                45.0, 0.0, 37_000e3, li, PropagationConditions()
            )
        assert _gain(out, "rx_system_temp_k") == 150.0


class TestAntennaScanLoss:
    def test_parametric_cosine_scan_loss(self) -> None:
        ant = ParametricAntenna(30.0, scan_loss_model="cosine")
        g = ant.gain_dbi(np.array([0.0, 60.0]), np.array([0.0, 0.0]), 12e9)
        assert g == pytest.approx([30.0, 30.0 + 10.0 * math.log10(0.5)])

    def test_parametric_unknown_scan_model_rejected(self) -> None:
        with pytest.raises(ValueError, match="scan_loss_model"):
            ParametricAntenna(30.0, scan_loss_model="magic")

    def test_pam_tracking_beam_loses_projected_aperture(self) -> None:
        from opensatcom.antenna.pam import PamArrayAntenna

        ant = PamArrayAntenna(8, 8, 0.5, 0.5)
        g = ant.gain_dbi(np.array([0.0, 60.0]), np.array([0.0, 0.0]), 12e9)
        assert g[1] == pytest.approx(g[0] + 10.0 * math.log10(0.5))


class TestCosineAntennaFrame:
    def test_offset_beam_peak_in_antenna_frame(self) -> None:
        ant = CosineRolloffAntenna(40.0, 1.0, boresight_az_deg=2.0, boresight_el_deg=0.0)
        # theta = 2 deg off the mechanical boresight toward phi = 0 is the beam peak.
        assert ant.gain_dbi(np.array([2.0]), np.array([0.0]), 12e9)[0] == pytest.approx(40.0)
        assert ant.gain_toward_dbi(2.0, 0.0, 12e9) == pytest.approx(40.0)

    def test_grid_offsets_match_small_angle_distance(self) -> None:
        ant = CosineRolloffAntenna(40.0, 1.0, boresight_az_deg=1.0, boresight_el_deg=1.0)
        g = ant.gain_toward_dbi(1.5, 1.0, 12e9)
        assert g == pytest.approx(40.0 - 12.0 * 0.5**2, abs=1e-3)


class TestNadirPhiMatchesPayloadGrid:
    """Nadir-pointing phi follows the payload grid: az offsets east, el offsets north."""

    def _gain_at(self, user_lat: float, user_lon: float, beam_az: float, beam_el: float) -> float:
        sat = CosineRolloffAntenna(
            40.0,
            1.0,
            sidelobe_floor_dbi=-30.0,
            boresight_az_deg=beam_az,
            boresight_el_deg=beam_el,
        )
        user = Terminal("ut", user_lat, user_lon, 0.0, system_noise_temp_k=150.0)
        li = _geo_downlink(sat, ParametricAntenna(30.0), ground=user)
        el, _, rng = terminal_look_angles(li)
        eta = off_nadir_deg(el, rng, 0.0)
        li = _geo_downlink(
            CosineRolloffAntenna(
                40.0,
                1.0,
                sidelobe_floor_dbi=-30.0,
                boresight_az_deg=beam_az * eta,
                boresight_el_deg=beam_el * eta,
            ),
            ParametricAntenna(30.0),
            ground=user,
        )
        out = DefaultLinkEngine().evaluate_terminals(li, PropagationConditions())
        return _gain(out, "tx_antenna_gain_dbi")

    def test_user_east_of_subsatellite_point(self) -> None:
        assert self._gain_at(0.0, 20.0, 1.0, 0.0) == pytest.approx(40.0, abs=0.05)
        assert self._gain_at(0.0, 20.0, 0.0, 1.0) < 0.0
        assert self._gain_at(0.0, 20.0, -1.0, 0.0) < 0.0

    def test_user_north_of_subsatellite_point(self) -> None:
        assert self._gain_at(20.0, 0.0, 0.0, 1.0) == pytest.approx(40.0, abs=0.05)
        assert self._gain_at(20.0, 0.0, 1.0, 0.0) < 0.0

    def test_user_south_west(self) -> None:
        # Bearing 225 deg from the sub-satellite point: grid direction (-1, -1)/sqrt(2).
        g = self._gain_at(-10.0, -10.0, -math.sqrt(0.5), -math.sqrt(0.5))
        assert g == pytest.approx(40.0, abs=0.3)
