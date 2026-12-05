"""Multi-beam payload: C/(N+I) margins, reuse, per-point geometry, throughput."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from opensatcom.antenna.cosine import CosineRolloffAntenna
from opensatcom.antenna.parametric import ParametricAntenna
from opensatcom.core.constants import EARTH_RADIUS_M
from opensatcom.core.models import PropagationConditions, RFChainModel, Scenario, Terminal
from opensatcom.link.geometry import ground_point_from_off_nadir
from opensatcom.payload.beam import Beam
from opensatcom.payload.beamset import BeamSet
from opensatcom.payload.capacity import compute_beam_map
from opensatcom.payload.interference import SimpleInterferenceModel
from opensatcom.propagation.composite import CompositePropagation
from opensatcom.propagation.fspl import FreeSpacePropagation

GEO_ALT = 35_786_000.0
SC = Scenario("dl", "downlink", 19.7e9, 200e6, "RHCP", "ebn0_db", 6.0)
RX_ANT = ParametricAntenna(35.0)
RX_TERM = Terminal("ut", 0.0, 0.0, 0.0, system_noise_temp_k=500.0)
COND = PropagationConditions()


def _beam(
    beam_id: str, az: float, el: float, channel: int = 0, polarization: str | None = None
) -> Beam:
    ant = CosineRolloffAntenna(35.0, 2.0, boresight_az_deg=az, boresight_el_deg=el)
    return Beam(beam_id, az, el, 100.0, ant, channel=channel, polarization=polarization)


def _beamset(
    beams: list[Beam], rf: RFChainModel | None = None, propagation: object = None
) -> BeamSet:
    return BeamSet(
        beams,
        SC,
        propagation or CompositePropagation([FreeSpacePropagation()]),  # type: ignore[arg-type]
        rf or RFChainModel(tx_power_w=100.0 * len(beams), tx_losses_db=0.0, rx_noise_temp_k=0.0),
    )


def _modem():  # type: ignore[no-untyped-def]
    from opensatcom.modem import (
        HysteresisACMPolicy,
        ModemModel,
        get_dvbs2_modcod_table,
        get_dvbs2_performance_curves,
    )

    mc = get_dvbs2_modcod_table()
    curves = get_dvbs2_performance_curves()
    return ModemModel(mc, curves, 1e-7, HysteresisACMPolicy(mc, curves, 1e-7))


class TestInterferenceEntersTheMargin:
    def test_ebn0_and_margin_include_interference(self) -> None:
        bs = _beamset([_beam("B0", 0.0, 0.0), _beam("B1", 5.0, 0.0)])
        r = SimpleInterferenceModel().evaluate(bs, "B0", 2.5, 0.0, 1200e3, RX_ANT, RX_TERM, COND)
        # With the bit rate equal to the bandwidth, Eb/(N0+I0) is C/(N+I).
        assert r.ebn0_db == pytest.approx(r.cnir_db, abs=1e-9)
        assert r.margin_db == pytest.approx(r.cnir_db - 6.0, abs=1e-9)
        assert r.cn0i_dbhz == pytest.approx(r.cnir_db + 10.0 * math.log10(200e6), abs=1e-9)
        # Thermal-only C/N0 is still reported and exceeds C/(N0+I0).
        assert r.cn0_dbhz > r.cn0i_dbhz

    def test_without_interference_ebn0_is_thermal(self) -> None:
        bs = _beamset([_beam("B0", 0.0, 0.0)])
        r = SimpleInterferenceModel().evaluate(bs, "B0", 0.0, 0.0, 1200e3, RX_ANT, RX_TERM, COND)
        assert r.ebn0_db == pytest.approx(r.cn0_dbhz - 10.0 * math.log10(200e6), abs=1e-9)

    def test_tx_losses_reduce_signal(self) -> None:
        lossless = _beamset([_beam("B0", 0.0, 0.0)])
        lossy = _beamset([_beam("B0", 0.0, 0.0)], rf=RFChainModel(100.0, 2.0, 0.0))
        m = SimpleInterferenceModel()
        a = m.evaluate(lossless, "B0", 0.0, 0.0, 1200e3, RX_ANT, RX_TERM, COND)
        b = m.evaluate(lossy, "B0", 0.0, 0.0, 1200e3, RX_ANT, RX_TERM, COND)
        assert a.signal_dbw - b.signal_dbw == pytest.approx(2.0, abs=1e-9)

    def test_ground_antenna_tracks_the_satellite(self) -> None:
        bs = _beamset([_beam("B0", 0.0, 0.0)])
        narrow = CosineRolloffAntenna(35.0, 1.0)
        m = SimpleInterferenceModel()
        flat = m.evaluate(bs, "B0", 2.5, 0.0, 1200e3, RX_ANT, RX_TERM, COND)
        dish = m.evaluate(bs, "B0", 2.5, 0.0, 1200e3, narrow, RX_TERM, COND)
        assert dish.signal_dbw == pytest.approx(flat.signal_dbw, abs=1e-9)


class TestFrequencyAndPolarizationReuse:
    def test_other_colour_does_not_interfere(self) -> None:
        bs = _beamset([_beam("B0", 0.0, 0.0, channel=0), _beam("B1", 5.0, 0.0, channel=1)])
        r = SimpleInterferenceModel().evaluate(bs, "B0", 2.5, 0.0, 1200e3, RX_ANT, RX_TERM, COND)
        assert r.sinr_db == math.inf

    def test_cross_polar_beam_is_attenuated_by_isolation(self) -> None:
        bs = _beamset([_beam("B0", 0.0, 0.0), _beam("B1", 5.0, 0.0, polarization="LHCP")])
        r = SimpleInterferenceModel(cross_pol_isolation_db=25.0).evaluate(
            bs, "B0", 2.5, 0.0, 1200e3, RX_ANT, RX_TERM, COND
        )
        # Equal gains at the midpoint: C/I is the isolation.
        assert r.sinr_db == pytest.approx(25.0, abs=0.01)

    def test_unknown_beam_polarization_rejected(self) -> None:
        with pytest.raises(ValueError, match="polarization"):
            _beam("B0", 0.0, 0.0, polarization="X")


class TestPerPointGeometry:
    def test_ground_point_from_off_nadir(self) -> None:
        el, rng = ground_point_from_off_nadir(0.0, GEO_ALT, 0.0)
        assert el == pytest.approx(90.0)
        assert rng == pytest.approx(GEO_ALT)
        r_s = EARTH_RADIUS_M + GEO_ALT
        el6, rng6 = ground_point_from_off_nadir(6.0, GEO_ALT, 0.0)
        assert math.cos(math.radians(el6)) == pytest.approx(
            r_s * math.sin(math.radians(6.0)) / EARTH_RADIUS_M
        )
        gamma = math.radians(90.0 - el6 - 6.0)
        assert rng6 == pytest.approx(
            math.sqrt(r_s**2 + EARTH_RADIUS_M**2 - 2 * r_s * EARTH_RADIUS_M * math.cos(gamma))
        )

    def test_beyond_the_limb_rejected(self) -> None:
        with pytest.raises(ValueError, match="limb"):
            ground_point_from_off_nadir(9.0, GEO_ALT, 0.0)

    def test_beam_map_feeds_ground_elevation_to_propagation(self) -> None:
        seen: list[tuple[float, float]] = []

        class Recorder:
            def total_path_loss_db(
                self, f_hz: float, elev_deg: float, range_m: float, cond: object
            ) -> float:
                seen.append((elev_deg, range_m))
                return FreeSpacePropagation().total_path_loss_db(f_hz, elev_deg, range_m, COND)

        bs = _beamset([_beam("B0", 0.0, 0.0)], propagation=Recorder())
        bm = compute_beam_map(
            bs, np.array([0.0, 6.0]), np.array([0.0]), RX_ANT, RX_TERM, cond=COND, sat_alt_m=GEO_ALT
        )
        expected = [ground_point_from_off_nadir(t, GEO_ALT, 0.0) for t in (0.0, 6.0)]
        assert seen == [pytest.approx(e) for e in expected]
        df = bm.to_dataframe()
        assert list(df["ground_elev_deg"]) == pytest.approx([e[0] for e in expected])
        assert list(df["range_m"]) == pytest.approx([e[1] for e in expected])

    def test_points_off_the_earth_are_skipped_with_a_warning(self) -> None:
        bs = _beamset([_beam("B0", 0.0, 0.0)])
        with pytest.warns(UserWarning, match="limb"):
            bm = compute_beam_map(
                bs,
                np.array([0.0, 12.0]),
                np.array([0.0]),
                RX_ANT,
                RX_TERM,
                cond=COND,
                sat_alt_m=GEO_ALT,
            )
        assert len(bm) == 1

    def test_needs_exactly_one_of_range_and_altitude(self) -> None:
        bs = _beamset([_beam("B0", 0.0, 0.0)])
        grid = (np.array([0.0]), np.array([0.0]))
        with pytest.raises(ValueError, match="sat_alt_m"):
            compute_beam_map(bs, *grid, RX_ANT, RX_TERM, cond=COND)
        with pytest.raises(ValueError, match="sat_alt_m"):
            compute_beam_map(bs, *grid, RX_ANT, RX_TERM, 1200e3, COND, sat_alt_m=GEO_ALT)


class TestThroughput:
    def test_modem_sets_point_and_beam_throughput(self) -> None:
        bs = _beamset([_beam("B0", 0.0, 0.0), _beam("B1", 5.0, 0.0)])
        bm = compute_beam_map(
            bs,
            np.array([0.0, 1.0, 4.0, 5.0]),
            np.array([0.0]),
            RX_ANT,
            RX_TERM,
            cond=COND,
            sat_alt_m=GEO_ALT,
            modem=_modem(),
        )
        df = bm.to_dataframe()
        assert df["throughput_mbps"].notna().all()
        assert df["selected_modcod"].notna().all()
        summary = bm.per_beam_summary()
        for bid in ("B0", "B1"):
            pts = df[df["serving_beam_id"] == bid]
            assert summary[bid]["throughput_mbps_mean"] == pytest.approx(
                pts["throughput_mbps"].mean()
            )
        # One carrier per beam: the payload total is the sum of beam means,
        # not the sum over grid points.
        assert bm.throughput_mbps_total == pytest.approx(
            sum(s["throughput_mbps_mean"] for s in summary.values())
        )

    def test_throughput_requirement(self) -> None:
        sc = Scenario("dl", "downlink", 19.7e9, 200e6, "RHCP", "throughput_mbps", 100.0)
        beams = [_beam("B0", 0.0, 0.0)]
        bs = BeamSet(
            beams,
            sc,
            CompositePropagation([FreeSpacePropagation()]),
            RFChainModel(100.0, 0.0, 0.0),
        )
        r = SimpleInterferenceModel().evaluate(
            bs, "B0", 0.0, 0.0, GEO_ALT, RX_ANT, RX_TERM, COND, modem=_modem()
        )
        assert r.throughput_mbps is not None
        assert r.margin_db == pytest.approx(10.0 * math.log10(r.throughput_mbps / 100.0))
        with pytest.raises(ValueError, match="modem"):
            SimpleInterferenceModel().evaluate(bs, "B0", 0.0, 0.0, GEO_ALT, RX_ANT, RX_TERM, COND)


class TestPowerBudget:
    def test_beam_powers_above_rf_chain_warn(self) -> None:
        with pytest.warns(UserWarning, match="tx_power_w"):
            _beamset(
                [_beam("B0", 0.0, 0.0), _beam("B1", 5.0, 0.0)], rf=RFChainModel(150.0, 0.0, 0.0)
            )

    def test_beam_powers_within_rf_chain_silent(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _beamset([_beam("B0", 0.0, 0.0), _beam("B1", 5.0, 0.0)])
