"""Properties that must hold over whole parameter ranges, not at single points.

- A stricter availability target can only increase the fade.
- Throughput can only grow with C/N0 when the ModCod is chosen statelessly.
- In a static channel the hysteresis ACM settles within one hold time on a
  supported ModCod and stays there.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from opensatcom.core.models import PropagationConditions
from opensatcom.modem.acm import HysteresisACMPolicy
from opensatcom.modem.dvbs2 import get_dvbs2_modcod_table, get_dvbs2_performance_curves
from opensatcom.modem.modem import ModemModel
from opensatcom.propagation.composite import CompositePropagation
from opensatcom.propagation.rain import RainAttenuationP618
from opensatcom.propagation.scintillation import ScintillationLoss

# P.618 scales the 0.01 % fade to p between 0.001 % and 5 %.
AVAILABILITIES = [0.95, 0.98, 0.99, 0.995, 0.999, 0.9995, 0.9999, 0.99999]
FREQS_HZ = [12e9, 20e9, 30e9, 40e9]
ELEVS_DEG = [10.0, 30.0, 60.0, 89.0]
LATS_DEG = [0.0, 40.0, 60.0]
TARGET_BLER = 1e-7


def _cond(lat_deg: float) -> PropagationConditions:
    return PropagationConditions(station_lat_deg=lat_deg, station_alt_m=100.0)


class TestFadeVersusAvailability:
    @pytest.mark.parametrize(
        ("f_hz", "elev_deg", "lat_deg"), list(itertools.product(FREQS_HZ, ELEVS_DEG, LATS_DEG))
    )
    def test_rain_fade_increases_with_availability(
        self, f_hz: float, elev_deg: float, lat_deg: float
    ) -> None:
        def fade(a: float) -> float:
            model = RainAttenuationP618(availability_target=a, rain_rate_mm_per_hr=42.0)
            return model.total_path_loss_db(f_hz, elev_deg, 1.0e6, _cond(lat_deg))

        # P.618-13 step 10 stops being monotonic below p = 0.01 % once the
        # 0.01 % fade passes about 90 dB (equator, 10 deg, 40 GHz here). The
        # model follows the Recommendation, so for such fades only
        # p >= 0.01 % is checked.
        availabilities = AVAILABILITIES
        if fade(0.9999) > 80.0:
            availabilities = [a for a in AVAILABILITIES if a <= 0.9999]
        fades = [fade(a) for a in availabilities]
        assert all(np.isfinite(fades))
        assert all(f >= 0.0 for f in fades)
        assert np.all(np.diff(fades) > 0.0), fades

    @pytest.mark.parametrize("region", ["B", "K", "N", "P"])
    def test_climate_region_fade_increases_with_availability(self, region: str) -> None:
        fades = [
            RainAttenuationP618(availability_target=a, climate_region=region).total_path_loss_db(
                20e9, 30.0, 1.0e6, _cond(40.0)
            )
            for a in AVAILABILITIES
        ]
        assert np.all(np.diff(fades) > 0.0), fades

    @pytest.mark.parametrize("elev_deg", ELEVS_DEG)
    def test_composite_rain_and_scintillation_increase_with_availability(
        self, elev_deg: float
    ) -> None:
        def loss(a: float) -> float:
            model = CompositePropagation(
                [
                    RainAttenuationP618(availability_target=a, rain_rate_mm_per_hr=42.0),
                    ScintillationLoss(availability_target=a),
                ]
            )
            return model.total_path_loss_db(20e9, elev_deg, 1.0e6, _cond(40.0))

        # P.618 scintillation covers p >= 0.01 %.
        fades = [loss(a) for a in AVAILABILITIES if a <= 0.9999]
        assert np.all(np.diff(fades) > 0.0), fades


def _modem(hold_time_s: float = 2.0, hysteresis_db: float = 0.5) -> ModemModel:
    modcods = get_dvbs2_modcod_table()
    curves = get_dvbs2_performance_curves()
    acm = HysteresisACMPolicy(
        modcods, curves, TARGET_BLER, hysteresis_db=hysteresis_db, hold_time_s=hold_time_s
    )
    return ModemModel(modcods, curves, TARGET_BLER, acm)


class TestThroughputVersusCarrierToNoise:
    @pytest.mark.parametrize("bandwidth_hz", [1e6, 36e6, 250e6])
    def test_stateless_throughput_never_decreases(self, bandwidth_hz: float) -> None:
        modem = _modem()
        rs_dbhz = 10.0 * np.log10(modem.symbol_rate_baud(bandwidth_hz))
        # Es/N0 from below the most robust ModCod to above the most efficient.
        cn0_dbhz = rs_dbhz + np.arange(-6.0, 20.0, 0.01)
        thr = np.array(
            [float(modem.evaluate(float(c), bandwidth_hz)["throughput_mbps"]) for c in cn0_dbhz]
        )
        assert np.all(np.diff(thr) >= 0.0)
        assert thr[-1] > thr[0]

    def test_selected_modcod_is_supported_wherever_one_is(self) -> None:
        modem = _modem()
        thresholds = modem.acm_policy.esn0_thresholds_db  # type: ignore[attr-defined]
        rs_dbhz = 10.0 * np.log10(modem.symbol_rate_baud(36e6))
        lowest = min(thresholds.values())
        for esn0 in np.arange(lowest, 20.0, 0.05):
            out = modem.evaluate(float(rs_dbhz + esn0), 36e6)
            assert thresholds[str(out["selected_modcod"])] <= esn0 + 1e-9
            assert float(out["esn0_margin_db"]) >= -1e-9


class TestAcmConvergence:
    HOLD_S = 2.0
    HYST_DB = 0.5

    def _run(self, esn0_series: list[float], dt_s: float = 0.5) -> list[str]:
        acm = _modem(self.HOLD_S, self.HYST_DB).acm_policy
        return [acm.select_modcod(e, i * dt_s).name for i, e in enumerate(esn0_series)]

    @pytest.mark.parametrize("esn0_db", [-1.0, 2.5, 6.0, 9.3, 12.0, 16.0])
    @pytest.mark.parametrize("start_db", [-3.0, 20.0])
    def test_settles_within_one_hold_time(self, esn0_db: float, start_db: float) -> None:
        # One step at a different Es/N0, then a static channel.
        dt_s = 0.5
        names = self._run([start_db] + [esn0_db] * 40, dt_s)
        settle = int(self.HOLD_S / dt_s) + 1
        assert len(set(names[settle:])) == 1, names

        modem = _modem(self.HOLD_S, self.HYST_DB)
        thresholds = modem.acm_policy.esn0_thresholds_db  # type: ignore[attr-defined]
        by_name = {mc.name: mc for mc in modem.modcods}
        final = by_name[names[-1]]
        if esn0_db >= min(thresholds.values()):
            # Supported, and no ModCod clearing the hysteresis is more efficient.
            assert thresholds[final.name] <= esn0_db
            better = [
                mc
                for mc in modem.modcods
                if thresholds[mc.name] + self.HYST_DB <= esn0_db
                and mc.net_spectral_eff_bps_per_hz() > final.net_spectral_eff_bps_per_hz()
            ]
            assert not better
        else:
            assert thresholds[final.name] == min(thresholds.values())

    def test_no_switching_on_a_static_channel_at_a_threshold(self) -> None:
        modem = _modem(self.HOLD_S, self.HYST_DB)
        thresholds = modem.acm_policy.esn0_thresholds_db  # type: ignore[attr-defined]
        for t in thresholds.values():
            names = self._run([t] * 30)
            assert len(set(names)) == 1, (t, names)
