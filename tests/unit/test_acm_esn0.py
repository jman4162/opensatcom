"""ACM and modem behaviour in the Es/N0 domain, against ETSI EN 302 307.

The DVB-S2 thresholds are the ideal Es/N0 values of ETSI EN 302 307-1
Table 13 (AWGN, normal FECFRAME, PER = 1e-7). Each ModCod's Eb/N0 threshold
is Es/N0 - 10 log10(bits_per_symbol * code_rate).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from opensatcom.antenna.parametric import ParametricAntenna
from opensatcom.core.models import (
    LinkInputs,
    ModCod,
    OpsPolicy,
    PropagationConditions,
    RFChainModel,
    Scenario,
    Terminal,
)
from opensatcom.link.engine import DefaultLinkEngine
from opensatcom.modem.acm import HysteresisACMPolicy
from opensatcom.modem.analytic_curves import AnalyticBERCurve
from opensatcom.modem.curves import TablePerformanceCurve
from opensatcom.modem.dvbs2 import get_dvbs2_modcod_table, get_dvbs2_performance_curves
from opensatcom.modem.modem import ModemModel
from opensatcom.propagation import FreeSpacePropagation
from opensatcom.world.providers import PrecomputedTrajectory, StaticEnvironmentProvider
from opensatcom.world.sim import SimpleWorldSim

# ETSI EN 302 307-1 Table 13: ideal Es/N0 (dB) at PER 1e-7, normal frames.
ETSI_TABLE_13_ESN0_DB = {
    "QPSK_1/4": -2.35,
    "QPSK_1/3": -1.24,
    "QPSK_2/5": -0.30,
    "QPSK_1/2": 1.00,
    "QPSK_3/5": 2.23,
    "QPSK_2/3": 3.10,
    "QPSK_3/4": 4.03,
    "QPSK_4/5": 4.68,
    "QPSK_5/6": 5.18,
    "QPSK_8/9": 6.20,
    "QPSK_9/10": 6.42,
    "8PSK_3/5": 5.50,
    "8PSK_2/3": 6.62,
    "8PSK_3/4": 7.91,
    "8PSK_5/6": 9.35,
    "8PSK_8/9": 10.69,
    "8PSK_9/10": 10.98,
    "16APSK_2/3": 8.97,
    "16APSK_3/4": 10.21,
    "16APSK_4/5": 11.03,
    "16APSK_5/6": 11.61,
    "16APSK_8/9": 12.89,
    "16APSK_9/10": 13.13,
    "32APSK_3/4": 12.73,
    "32APSK_4/5": 13.64,
    "32APSK_5/6": 14.28,
    "32APSK_8/9": 15.69,
    "32APSK_9/10": 16.05,
}


def _dvbs2_modem(target_bler: float = 1e-7, hold_time_s: float = 2.0) -> ModemModel:
    modcods = get_dvbs2_modcod_table()
    curves = get_dvbs2_performance_curves()
    acm = HysteresisACMPolicy(modcods, curves, target_bler, hold_time_s=hold_time_s)
    return ModemModel(modcods, curves, target_bler, acm)


def _geo_link(tx_power_w: float, modem: ModemModel | None) -> LinkInputs:
    return LinkInputs(
        tx_terminal=Terminal("GEO", 0.0, 0.0, 35_786_000.0),
        rx_terminal=Terminal("GS", 0.0, 0.0, 0.0, system_noise_temp_k=150.0),
        scenario=Scenario("ku", "downlink", 12e9, 36e6, "RHCP", "ebn0_db", 0.0),
        tx_antenna=ParametricAntenna(40.0),
        rx_antenna=ParametricAntenna(40.0),
        propagation=FreeSpacePropagation(),
        rf_chain=RFChainModel(tx_power_w, 0.0, 0.0),
        modem=modem,
    )


class TestDvbs2Thresholds:
    def test_esn0_thresholds_match_etsi_table_13(self) -> None:
        acm = _dvbs2_modem(target_bler=1e-7).acm_policy
        thresholds = acm.esn0_thresholds_db
        for name, esn0 in ETSI_TABLE_13_ESN0_DB.items():
            assert thresholds[name] == pytest.approx(esn0, abs=1e-6), name

    def test_32apsk_9_10_ebn0_threshold(self) -> None:
        # 16.05 dB - 10 log10(5 * 0.9) = 9.518 dB
        curves = get_dvbs2_performance_curves()
        assert curves["32APSK_9/10"].required_ebn0_db(1e-7) == pytest.approx(9.518, abs=1e-3)

    def test_qpsk_1_4_ebn0_threshold(self) -> None:
        # -2.35 dB - 10 log10(2 * 0.25) = +0.660 dB
        curves = get_dvbs2_performance_curves()
        assert curves["QPSK_1/4"].required_ebn0_db(1e-7) == pytest.approx(0.660, abs=1e-3)


class TestAnalyticBERCurve:
    def test_bler_at_anchor_equals_reference_bler(self) -> None:
        curve = AnalyticBERCurve(2.0, 0.5, required_ebn0_ref_db=1.0, reference_bler=1e-7)
        assert curve.bler(1.0) == pytest.approx(1e-7, rel=1e-6)

    def test_ldpc_waterfall_is_steep(self) -> None:
        # Normal-frame LDPC: PER falls from 1e-1 to 1e-7 within about half a dB.
        curve = AnalyticBERCurve(2.0, 0.5, required_ebn0_ref_db=1.0, reference_bler=1e-7)
        width = curve.required_ebn0_db(1e-7) - curve.required_ebn0_db(1e-1)
        assert 0.2 < width < 0.6

    def test_rejects_out_of_range_target(self) -> None:
        curve = AnalyticBERCurve(2.0, 0.5, required_ebn0_ref_db=1.0)
        with pytest.raises(ValueError):
            curve.required_ebn0_db(0.0)
        with pytest.raises(ValueError):
            curve.required_ebn0_db(1.0)


class TestHysteresisACMEsN0:
    def test_fresh_policy_selects_best_feasible_modcod(self) -> None:
        acm = _dvbs2_modem().acm_policy
        assert acm.select_modcod(30.0, 0.0).name == "32APSK_9/10"

    def test_fresh_policy_without_margin_selects_lowest(self) -> None:
        acm = _dvbs2_modem().acm_policy
        assert acm.select_modcod(-10.0, 0.0).name == "QPSK_1/4"

    def test_upstep_jumps_to_best_after_hold_time(self) -> None:
        acm = _dvbs2_modem(hold_time_s=2.0).acm_policy
        assert acm.select_modcod(-2.0, 0.0).name == "QPSK_1/4"
        # Within the hold time the policy stays put.
        assert acm.select_modcod(30.0, 1.0).name == "QPSK_1/4"
        # After it, one call moves straight to the best ModCod.
        assert acm.select_modcod(30.0, 3.0).name == "32APSK_9/10"

    def test_downstep_is_immediate_to_supported_modcod(self) -> None:
        acm = _dvbs2_modem().acm_policy
        acm.select_modcod(30.0, 0.0)
        # 5.0 dB Es/N0 supports QPSK 4/5 (4.68) but not QPSK 5/6 (5.18).
        assert acm.select_modcod(5.0, 0.5).name == "QPSK_4/5"

    def test_hysteresis_blocks_marginal_upstep(self) -> None:
        acm = _dvbs2_modem(hold_time_s=0.0).acm_policy
        assert acm.select_modcod(4.70, 0.0).name == "QPSK_4/5"
        # QPSK 5/6 needs 5.18 + 0.5 dB of hysteresis.
        assert acm.select_modcod(5.50, 1.0).name == "QPSK_4/5"
        assert acm.select_modcod(5.70, 2.0).name == "QPSK_5/6"

    def test_best_modcod_is_stateless(self) -> None:
        acm = _dvbs2_modem().acm_policy
        acm.select_modcod(-10.0, 0.0)
        assert acm.best_modcod(30.0).name == "32APSK_9/10"
        assert acm.select_modcod(-10.0, 0.1).name == "QPSK_1/4"


class TestModemModel:
    def test_rejects_mixed_rolloff(self) -> None:
        modcods = [
            ModCod("A", 2.0, 0.5, rolloff=0.2),
            ModCod("B", 2.0, 0.75, rolloff=0.35),
        ]
        curves = {
            "A": TablePerformanceCurve([(0.0, 0.5), (5.0, 1e-7)]),
            "B": TablePerformanceCurve([(2.0, 0.5), (7.0, 1e-7)]),
        }
        acm = HysteresisACMPolicy(modcods, curves, 1e-7)
        with pytest.raises(ValueError, match="rolloff"):
            ModemModel(modcods, curves, 1e-7, acm)

    def test_evaluate_reports_consistent_rates(self) -> None:
        modem = _dvbs2_modem()
        # Rs = 36 MHz / 1.2 = 30 Msym/s; C/N0 = Es/N0 + 10 log10(Rs).
        cn0_dbhz = 30.0 + 10.0 * math.log10(30e6)
        result = modem.evaluate(cn0_dbhz, 36e6, 0.0)
        assert result["selected_modcod"] == "32APSK_9/10"
        assert result["esn0_db"] == pytest.approx(30.0)
        assert result["info_rate_bps"] == pytest.approx(30e6 * 4.5)
        assert result["ebn0_db"] == pytest.approx(30.0 - 10.0 * math.log10(4.5))
        assert result["throughput_mbps"] == pytest.approx(135.0, rel=1e-6)

    def test_legacy_throughput_mbps_reads_input_as_c_over_n(self) -> None:
        modem = _dvbs2_modem()
        # C/N 30 dB in 36 MHz -> Es/N0 = 30 + 10 log10(1.2) = 30.79 dB.
        result = modem.throughput_mbps(30.0, 36e6, 0.0)
        assert result["esn0_db"] == pytest.approx(30.0 + 10.0 * math.log10(1.2))
        assert result["selected_modcod"] == "32APSK_9/10"


class TestLinkEngineWithModem:
    @pytest.mark.parametrize("tx_power_w", [10.0, 100.0, 1000.0, 10000.0])
    def test_strong_links_reach_highest_modcod(self, tx_power_w: float) -> None:
        engine = DefaultLinkEngine()
        out = engine.evaluate_snapshot(
            45.0, 0.0, 37_000e3, _geo_link(tx_power_w, _dvbs2_modem()), PropagationConditions()
        )
        assert out.selected_modcod == "32APSK_9/10"
        assert out.throughput_mbps == pytest.approx(135.0, rel=1e-6)

    def test_throughput_nondecreasing_with_link_strength(self) -> None:
        engine = DefaultLinkEngine()
        powers = np.logspace(-3, 2, 30)
        thr = [
            engine.evaluate_snapshot(
                45.0, 0.0, 37_000e3, _geo_link(float(p), _dvbs2_modem()), PropagationConditions()
            ).throughput_mbps
            for p in powers
        ]
        assert all(b >= a - 1e-9 for a, b in zip(thr, thr[1:], strict=False))
        assert thr[0] < thr[-1]

    def test_ebn0_uses_selected_modcod_rate(self) -> None:
        engine = DefaultLinkEngine()
        out = engine.evaluate_snapshot(
            45.0, 0.0, 37_000e3, _geo_link(1000.0, _dvbs2_modem()), PropagationConditions()
        )
        assert out.breakdown is not None
        # 32APSK 9/10 in 36 MHz carries 135 Mbit/s.
        assert out.breakdown["data_rate_bps"] == pytest.approx(135e6)
        assert out.ebn0_db == pytest.approx(out.cn0_dbhz - 10.0 * math.log10(135e6))


class TestWorldSimWithModem:
    def _pass(self) -> PrecomputedTrajectory:
        n = 60
        t = np.arange(n, dtype=float)
        elev = np.full(n, 45.0)
        return PrecomputedTrajectory.from_arrays(t, elev, np.zeros(n), np.full(n, 37_000e3))

    def test_mission_records_modcod_and_full_throughput(self) -> None:
        li = _geo_link(1000.0, _dvbs2_modem())
        out = SimpleWorldSim().run(
            li, self._pass(), OpsPolicy(min_elevation_deg=5.0),
            StaticEnvironmentProvider(PropagationConditions()),
        )
        assert out.selected_modcod is not None
        assert set(out.selected_modcod) == {"32APSK_9/10"}
        assert out.throughput_mbps is not None
        assert np.allclose(out.throughput_mbps, 135.0)

    def test_repeated_runs_are_identical(self) -> None:
        li = _geo_link(0.05, _dvbs2_modem())
        sim = SimpleWorldSim()
        env = StaticEnvironmentProvider(PropagationConditions())
        first = sim.run(li, self._pass(), OpsPolicy(min_elevation_deg=5.0), env)
        second = sim.run(li, self._pass(), OpsPolicy(min_elevation_deg=5.0), env)
        assert first.selected_modcod == second.selected_modcod
        assert first.throughput_mbps is not None and second.throughput_mbps is not None
        assert np.array_equal(first.throughput_mbps, second.throughput_mbps)
