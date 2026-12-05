"""Contract tests against the vendored EdgeFEM golden fixture.

The fixture pair under tests/fixtures/edgefem/ is producer-owned: EdgeFEM's
``edgefem.contract`` module writes it, and ``scripts/refresh_edgefem_fixture.py``
re-vendors it when the producer bumps its FIXTURE_REVISION. These tests pin
what this repo's loader assumes about that format, so a format change breaks a
test here instead of silently producing wrong physics.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from opensatcom.antenna.coupling import CouplingAwareAntenna
from opensatcom.antenna.edgefem_json_loader import load_array_package
from opensatcom.antenna.edgefem_loader import CouplingData

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "edgefem"
GOLDEN_JSON = FIXTURES / "golden_array_package.json"
GOLDEN_CSV = FIXTURES / "golden_patterns.csv"


@pytest.fixture(scope="module")
def loaded() -> CouplingData:
    return load_array_package(GOLDEN_JSON, GOLDEN_CSV)


class TestHandshake:
    def test_rejects_wrong_format(self, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text('{"format": "SomethingElse", "version": "1.0"}')
        with pytest.raises(ValueError, match="not an EdgeFEM ArrayPackage"):
            load_array_package(bad)

    def test_rejects_unknown_version(self, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text('{"format": "EdgeFEM_ArrayPackage", "version": "9.9"}')
        with pytest.raises(ValueError, match="unsupported ArrayPackage version"):
            load_array_package(bad)


class TestGoldenFixture:
    def test_shapes(self, loaded):
        assert loaded.n_elements == 4
        assert loaded.coupling_matrix.shape == (4, 4)
        assert loaded.array_positions_m.shape == (4, 3)
        assert loaded.element_patterns.shape == (
            4,
            loaded.theta_grid_deg.size,
            loaded.phi_grid_deg.size,
        )

    def test_grids_are_degrees_and_monotonic(self, loaded):
        assert loaded.theta_grid_deg[0] == -90.0
        assert loaded.theta_grid_deg[-1] == 90.0
        assert np.all(np.diff(loaded.theta_grid_deg) > 0)
        assert np.all(np.diff(loaded.phi_grid_deg) > 0)

    def test_complex_fold_against_hand_values(self, loaded):
        """The producer pins S00 = -15 dB at +30 deg; the [re, im] fold must
        recover it exactly."""
        s00 = loaded.coupling_matrix[0, 0]
        assert abs(s00) == pytest.approx(10 ** (-15 / 20), rel=1e-9)
        assert math.degrees(math.atan2(s00.imag, s00.real)) == pytest.approx(30.0, abs=1e-6)
        s01 = loaded.coupling_matrix[0, 1]
        assert abs(s01) == pytest.approx(10 ** (-20 / 20), rel=1e-9)

    def test_positions_in_metres(self, loaded):
        # 15 mm lattice from the producer's canonical package.
        xs = sorted(set(loaded.array_positions_m[:, 0]))
        assert xs == pytest.approx([0.0, 0.015])

    def test_frequency_selection(self):
        data = load_array_package(GOLDEN_JSON, GOLDEN_CSV, freq_hz=10.6e9)
        assert data.freq_hz == pytest.approx(10.5e9)
        # The second S-matrix is the first scaled by 0.95 in the fixture.
        base = load_array_package(GOLDEN_JSON, GOLDEN_CSV)
        assert data.coupling_matrix[0, 0] == pytest.approx(0.95 * base.coupling_matrix[0, 0])

    def test_pattern_boresight_values(self, loaded):
        """E-cut boresight magnitude 1.0, H-cut 0.9, per the producer fixture;
        at phi = 0 the separable reconstruction returns the E cut exactly."""
        t0 = int(np.argmin(np.abs(loaded.theta_grid_deg)))
        p0 = int(np.argmin(np.abs(loaded.phi_grid_deg)))
        p90 = int(np.argmin(np.abs(loaded.phi_grid_deg - 90.0)))
        assert abs(loaded.element_patterns[0, t0, p0]) == pytest.approx(1.0, abs=1e-9)
        assert abs(loaded.element_patterns[0, t0, p90]) == pytest.approx(0.9, abs=1e-9)


class TestCouplingAwareAntennaEndToEnd:
    def test_evaluates_from_the_golden_fixture(self, loaded):
        """The full chain runs on real producer output, not the synthetic npz."""
        ant = CouplingAwareAntenna(loaded)
        theta = np.array([0.0, 20.0, 45.0])
        phi = np.zeros(3)
        gains = ant.gain_dbi(theta, phi, 10.0e9)
        assert gains.shape == (3,)
        assert np.all(np.isfinite(gains))
        # Boresight beats 45 degrees off for a broadside-steered array of
        # cosine-like elements.
        assert gains[0] > gains[2]

    def test_embedded_patterns_get_no_coupling_matrix(self):
        """Hand-computable 2-port pin: embedded patterns are superposed as they are.

        Earlier versions applied (I + S)^-1 here, counting the coupling that
        embedded patterns already contain a second time.
        """
        s = np.array([[0.1 + 0.0j, 0.05 + 0.0j], [0.05 + 0.0j, 0.1 + 0.0j]])
        kwargs = dict(
            element_patterns=np.ones((2, 3, 3), dtype=complex),
            theta_grid_deg=np.array([-45.0, 0.0, 45.0]),
            phi_grid_deg=np.array([0.0, 90.0, 180.0]),
            freq_hz=10e9,
            array_positions_m=np.array([[0.0, 0.0], [0.015, 0.0]]),
        )
        ant = CouplingAwareAntenna(CouplingData(coupling_matrix=s, **kwargs))
        g = ant.gain_dbi(np.array([0.0]), np.array([0.0]), 10e9)[0]
        # |w1 + w2|^2 / (|w1|^2 + |w2|^2) = 2, times the port efficiency 1 - 0.1^2.
        assert g == pytest.approx(10.0 * np.log10(2.0 * (1.0 - 0.01)), abs=1e-12)
        # The active reflection at broadside is S11 + S12 at each port.
        np.testing.assert_allclose(ant.active_reflection, [0.15, 0.15], atol=1e-12)


class TestAngleConvention:
    def test_first_argument_is_theta_from_normal(self):
        """Regression for the theta/azimuth inversion.

        Build a pattern that is nonzero only at theta = +30 deg on the grid.
        Calling gain_dbi(30, 0) must find it; before the fix the first
        argument was read as azimuth while the grid lookup used it as theta,
        so the pattern and the array factor disagreed about the direction.
        """
        theta_grid = np.array([-30.0, 0.0, 30.0])
        phi_grid = np.array([0.0, 180.0, 360.0])
        patterns = np.zeros((1, 3, 3), dtype=complex)
        patterns[0, 2, :] = 1.0  # only theta = +30 responds
        data = CouplingData(
            coupling_matrix=np.zeros((1, 1), dtype=complex),
            element_patterns=patterns,
            theta_grid_deg=theta_grid,
            phi_grid_deg=phi_grid,
            freq_hz=10e9,
            array_positions_m=np.array([[0.0, 0.0]]),
        )
        ant = CouplingAwareAntenna(data)
        on = ant.gain_dbi(np.array([30.0]), np.array([0.0]), 10e9)[0]
        off = ant.gain_dbi(np.array([0.0]), np.array([30.0]), 10e9)[0]
        assert on > -50.0, "pattern at theta=30 not found via the first argument"
        assert off < -100.0, "azimuth=30 must not hit the theta=30 pattern row"
