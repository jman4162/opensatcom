"""Golden tests for beam map / multi-beam interference computations.

The two-beam values are worked by hand in the docstring. The four-beam
aggregates are regression pins over the same per-point arithmetic; if the
interference math or antenna model changes, re-derive the two-beam case
before updating them.
"""

import numpy as np
import pytest

from opensatcom.antenna.cosine import CosineRolloffAntenna
from opensatcom.antenna.parametric import ParametricAntenna
from opensatcom.core.models import (
    PropagationConditions,
    RFChainModel,
    Scenario,
    Terminal,
)
from opensatcom.payload.beam import Beam
from opensatcom.payload.beamset import BeamSet
from opensatcom.payload.capacity import compute_beam_map
from opensatcom.payload.interference import SimpleInterferenceModel
from opensatcom.propagation.composite import CompositePropagation
from opensatcom.propagation.fspl import FreeSpacePropagation

# Shared test fixtures
_SC = Scenario("dl", "downlink", 19.7e9, 200e6, "RHCP", "ebn0_db", 6.0)
_PROP = CompositePropagation([FreeSpacePropagation()])
# Total payload power covers four 100 W beams.
_RF = RFChainModel(tx_power_w=400.0, tx_losses_db=0.0, rx_noise_temp_k=500.0)
_RX_ANT = ParametricAntenna(gain_dbi=35.0)
_RX_TERM = Terminal("ut", 0.0, 0.0, 0.0, system_noise_temp_k=500.0)
_RANGE_M = 1200e3


@pytest.mark.golden
class TestBeamMapGolden:
    def test_2beam_midpoint_sinr(self) -> None:
        """2 beams at (0,0) and (5,0), victim at (2.5,0), worked by hand.

        Each beam is 2.5 deg off axis: G = 35 - 12 (2.5/2)^2 = 16.25 dBi, so
        EIRP = 20 + 16.25 = 36.25 dBW from either beam and C/I = 0 dB.
        FSPL(19.7 GHz, 1200 km) = 179.92 dB, G/T = 35 - 10 log10(500) =
        8.01 dB/K, so C/N0 = 36.25 - 179.92 + 8.01 + 228.60 = 92.94 dB-Hz
        and C/N = 92.94 - 83.01 = 9.93 dB. C/(N+I) = -10 log10(10^-0.993 + 1)
        = -0.42 dB, and the margin against Eb/N0 = 6 dB (bit rate = bandwidth)
        is -6.42 dB.
        """
        ant0 = CosineRolloffAntenna(
            peak_gain_dbi=35.0, theta_3db_deg=2.0,
            boresight_az_deg=0.0, boresight_el_deg=0.0,
        )
        ant1 = CosineRolloffAntenna(
            peak_gain_dbi=35.0, theta_3db_deg=2.0,
            boresight_az_deg=5.0, boresight_el_deg=0.0,
        )
        b0 = Beam("B0", 0.0, 0.0, 100.0, ant0)
        b1 = Beam("B1", 5.0, 0.0, 100.0, ant1)
        bs = BeamSet([b0, b1], _SC, _PROP, _RF)

        model = SimpleInterferenceModel()
        result = model.evaluate(
            bs, "B0", 2.5, 0.0, _RANGE_M, _RX_ANT, _RX_TERM, PropagationConditions()
        )

        assert result.sinr_db == pytest.approx(0.0, abs=0.01)
        assert result.cn0_dbhz == pytest.approx(92.94, abs=0.1)
        assert result.cnir_db == pytest.approx(-0.42, abs=0.1)
        # The margin counts interference: Eb/(N0+I0) - 6 dB with the bit
        # rate equal to the bandwidth is C/(N+I) - 6 dB. (Before 0.8 the
        # margin used thermal noise only and read +3.93 dB here.)
        assert result.margin_db == pytest.approx(-6.42, abs=0.1)

    def test_4beam_capacity_map(self) -> None:
        """4 beams in a square, 5x5 grid: regression pins on the aggregates."""
        positions = [(0.0, 0.0), (5.0, 0.0), (0.0, 5.0), (5.0, 5.0)]
        beams = []
        for i, (az, el) in enumerate(positions):
            ant = CosineRolloffAntenna(
                peak_gain_dbi=35.0, theta_3db_deg=2.0,
                boresight_az_deg=az, boresight_el_deg=el,
            )
            beams.append(Beam(f"B{i}", az, el, 100.0, ant))

        bs = BeamSet(beams, _SC, _PROP, _RF)
        grid_az = np.arange(-2, 8, 2.0)
        grid_el = np.arange(-2, 8, 2.0)

        bm = compute_beam_map(
            bs, grid_az, grid_el, _RX_ANT, _RX_TERM, _RANGE_M, PropagationConditions()
        )

        assert len(bm) == 25
        assert bm.sinr_db_mean == pytest.approx(31.08, abs=0.1)
        assert bm.sinr_db_min == pytest.approx(11.92, abs=0.1)
        assert bm.margin_db_mean == pytest.approx(9.90, abs=0.1)  # 10.68 with C/N only

    def test_single_beam_infinite_sinr(self) -> None:
        """Single beam: no interference → SINR = infinity."""
        import math

        ant = CosineRolloffAntenna(
            peak_gain_dbi=35.0, theta_3db_deg=2.0,
            boresight_az_deg=0.0, boresight_el_deg=0.0,
        )
        beam = Beam("B0", 0.0, 0.0, 100.0, ant)
        bs = BeamSet([beam], _SC, _PROP, _RF)

        model = SimpleInterferenceModel()
        result = model.evaluate(
            bs, "B0", 0.0, 0.0, _RANGE_M, _RX_ANT, _RX_TERM, PropagationConditions()
        )

        assert result.sinr_db == math.inf
        assert result.cn0_dbhz > 90.0
