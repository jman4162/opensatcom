"""Golden tests for the EdgeFEM coupling-aware antenna, derived from the fixture."""

from pathlib import Path

import numpy as np
import pytest

from opensatcom.antenna.coupling import CouplingAwareAntenna

FIXTURE_PATH = Path(__file__).parent.parent / "fixtures" / "synthetic_coupling.npz"


class TestCouplingGolden:
    def test_boresight_gain(self) -> None:
        """Broadside gain of the 4-element synthetic array at 10 GHz.

        At broadside the planar array adds no path phase, the fixture has
        S_nn = 0 and uniform weights, so the embedded-pattern realized gain
        is |sum_n g_n(0, 0)|^2 / N. The fixture's patterns are unit
        amplitude at broadside with 0 to 1.7 deg of phase spread, giving
        10 log10(4) less 0.0005 dB = 6.0201 dBi.
        """
        data = np.load(FIXTURE_PATH)
        i = int(np.flatnonzero(data["theta_grid_deg"] == 0.0)[0])
        j = int(np.flatnonzero(data["phi_grid_deg"] == 0.0)[0])
        g0 = data["element_patterns"][:, i, j]
        assert np.allclose(np.diag(data["coupling_matrix"]), 0.0)
        expected_dbi = 10.0 * np.log10(abs(g0.sum()) ** 2 / len(g0))

        ant = CouplingAwareAntenna.from_npz(FIXTURE_PATH)
        gain = ant.gain_dbi(np.array([0.0]), np.array([0.0]), 10e9)
        assert gain[0] == pytest.approx(expected_dbi, abs=1e-9)
        assert gain[0] == pytest.approx(6.0201, abs=1e-4)

    def test_steered_gain_shift(self) -> None:
        """Steered array gain at steer direction should exceed broadside at same angle."""
        ant_broadside = CouplingAwareAntenna.from_npz(FIXTURE_PATH)
        # steering_el_deg maps to theta (polar from the array normal); the
        # old value steered azimuth at broadside, which is a no-op.
        ant_steered = CouplingAwareAntenna.from_npz(
            FIXTURE_PATH, steering_az_deg=0.0, steering_el_deg=20.0
        )
        theta = np.array([20.0])
        phi = np.array([0.0])
        g_broad = ant_broadside.gain_dbi(theta, phi, 10e9)[0]
        g_steer = ant_steered.gain_dbi(theta, phi, 10e9)[0]
        assert g_steer > g_broad
