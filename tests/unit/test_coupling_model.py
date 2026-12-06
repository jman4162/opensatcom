"""CouplingAwareAntenna physics: embedded vs isolated patterns, active mismatch."""

from __future__ import annotations

import math
import time
import warnings

import numpy as np
import pytest

from opensatcom.antenna.coupling import CouplingAwareAntenna
from opensatcom.antenna.edgefem_loader import CouplingData

S_OFF = 0.3 + 0.2j


def _two_element(
    s: np.ndarray, patterns: np.ndarray | None = None, phi_grid: np.ndarray | None = None
) -> CouplingData:
    theta_grid = np.array([0.0, 30.0, 60.0, 90.0])
    phi_grid = phi_grid if phi_grid is not None else np.array([0.0, 90.0, 180.0, 270.0, 360.0])
    if patterns is None:
        patterns = np.ones((2, theta_grid.size, phi_grid.size), dtype=complex)
    return CouplingData(
        coupling_matrix=s,
        element_patterns=patterns,
        theta_grid_deg=theta_grid,
        phi_grid_deg=phi_grid,
        freq_hz=10e9,
        array_positions_m=np.array([[0.0, 0.0], [0.015, 0.0]]),
    )


def _gain(ant: CouplingAwareAntenna, theta: float = 0.0, phi: float = 0.0) -> float:
    return float(ant.gain_dbi(np.array([theta]), np.array([phi]), 10e9)[0])


class TestEmbeddedPatterns:
    def test_mutual_coupling_is_not_applied_again(self) -> None:
        """Embedded patterns already contain coupling: broadside gain is |sum w|^2."""
        s = np.array([[0.0, S_OFF], [S_OFF, 0.0]])
        ant = CouplingAwareAntenna(_two_element(s), pattern_kind="embedded")
        assert _gain(ant) == pytest.approx(10.0 * math.log10(2.0), abs=1e-9)

    def test_port_self_mismatch_converts_gain_to_realized_gain(self) -> None:
        s = np.diag([0.5, 0.5]).astype(complex)
        ant = CouplingAwareAntenna(_two_element(s))
        assert _gain(ant) == pytest.approx(10.0 * math.log10(2.0 * 0.75), abs=1e-9)

    def test_default_is_embedded(self) -> None:
        s = np.array([[0.0, S_OFF], [S_OFF, 0.0]])
        assert _gain(CouplingAwareAntenna(_two_element(s))) == pytest.approx(
            _gain(CouplingAwareAntenna(_two_element(s), pattern_kind="embedded"))
        )


class TestIsolatedPatterns:
    def test_active_mismatch_reduces_gain(self) -> None:
        s = np.array([[0.0, S_OFF], [S_OFF, 0.0]])
        ant = CouplingAwareAntenna(_two_element(s), pattern_kind="isolated")
        # Broadside weights w = [1, 1]/sqrt(2): S w = S_OFF w, so the active
        # reflection is S_OFF at both ports.
        expected = 2.0 * (1.0 - abs(S_OFF) ** 2)
        assert _gain(ant) == pytest.approx(10.0 * math.log10(expected), abs=1e-9)

    def test_uncoupled_isolated_equals_embedded(self) -> None:
        s = np.zeros((2, 2), dtype=complex)
        a = CouplingAwareAntenna(_two_element(s), pattern_kind="isolated")
        b = CouplingAwareAntenna(_two_element(s), pattern_kind="embedded")
        assert _gain(a, 20.0, 0.0) == pytest.approx(_gain(b, 20.0, 0.0), abs=1e-9)


class TestActiveReflection:
    def test_active_reflection_and_mismatch_loss(self) -> None:
        s = np.array([[0.0, S_OFF], [S_OFF, 0.0]])
        ant = CouplingAwareAntenna(_two_element(s))
        np.testing.assert_allclose(ant.active_reflection, [S_OFF, S_OFF], atol=1e-12)
        assert ant.mismatch_loss_db == pytest.approx(
            -10.0 * math.log10(1.0 - abs(S_OFF) ** 2), abs=1e-12
        )

    def test_active_reflection_depends_on_steering(self) -> None:
        s = np.array([[0.0, S_OFF], [S_OFF, 0.0]])
        broadside = CouplingAwareAntenna(_two_element(s))
        scanned = CouplingAwareAntenna(_two_element(s), steering_el_deg=40.0)
        assert not np.allclose(broadside.active_reflection, scanned.active_reflection)

    def test_unknown_pattern_kind_rejected(self) -> None:
        s = np.zeros((2, 2), dtype=complex)
        with pytest.raises(ValueError, match="pattern_kind"):
            CouplingAwareAntenna(_two_element(s), pattern_kind="active")


class TestPatternLookup:
    def test_phi_wraps_around(self) -> None:
        phi_grid = np.array([0.0, 90.0, 180.0, 270.0])  # does not reach 360
        patterns = np.ones((2, 4, 4), dtype=complex)
        ant = CouplingAwareAntenna(
            _two_element(np.zeros((2, 2), dtype=complex), patterns, phi_grid)
        )
        g = ant.gain_dbi(np.array([30.0, 30.0, 30.0]), np.array([350.0, -10.0, 0.0]), 10e9)
        assert np.all(g > -10.0)
        assert g[0] == pytest.approx(g[1], abs=1e-9)

    def test_signed_phi_grid(self) -> None:
        phi_grid = np.array([-180.0, -90.0, 0.0, 90.0, 180.0])
        patterns = np.ones((2, 4, 5), dtype=complex)
        ant = CouplingAwareAntenna(
            _two_element(np.zeros((2, 2), dtype=complex), patterns, phi_grid)
        )
        g = ant.gain_dbi(np.array([30.0, 30.0]), np.array([270.0, -90.0]), 10e9)
        assert np.all(g > -10.0)
        assert g[0] == pytest.approx(g[1], abs=1e-9)

    def test_half_plane_grid_with_signed_theta(self) -> None:
        """Cut-style grid: theta in [-90, 90], phi in [-90, 90]; (theta, 180) = (-theta, 0)."""
        theta_grid = np.array([-60.0, -30.0, 0.0, 30.0, 60.0])
        phi_grid = np.array([-90.0, 0.0, 90.0])
        patterns = np.ones((1, 5, 3), dtype=complex)
        patterns[0, 1, :] = 0.25  # theta = -30
        data = CouplingData(
            coupling_matrix=np.zeros((1, 1), dtype=complex),
            element_patterns=patterns,
            theta_grid_deg=theta_grid,
            phi_grid_deg=phi_grid,
            freq_hz=10e9,
            array_positions_m=np.array([[0.0, 0.0]]),
        )
        ant = CouplingAwareAntenna(data)
        g = ant.gain_dbi(np.array([30.0, 30.0, -30.0]), np.array([180.0, 0.0, 0.0]), 10e9)
        assert g[0] == pytest.approx(20.0 * math.log10(0.25), abs=1e-9)
        assert g[1] == pytest.approx(0.0, abs=1e-9)
        assert g[2] == pytest.approx(g[0], abs=1e-9)

    @pytest.mark.parametrize(
        "phi_grid, phi_query",
        [
            (np.array([0.0, 90.0]), 135.0),  # E/H cuts
            (np.arange(0.0, 176.0, 5.0), 178.0),  # half turn without its closing row
            (np.arange(0.0, 176.0, 5.0), 358.0),
        ],
    )
    def test_cut_grid_under_half_a_turn_covers_every_phi(
        self, phi_grid: np.ndarray, phi_query: float
    ) -> None:
        theta_grid = np.linspace(-90.0, 90.0, 7)
        data = CouplingData(
            coupling_matrix=np.zeros((1, 1), dtype=complex),
            element_patterns=np.ones((1, theta_grid.size, phi_grid.size), dtype=complex),
            theta_grid_deg=theta_grid,
            phi_grid_deg=phi_grid,
            freq_hz=10e9,
            array_positions_m=np.array([[0.0, 0.0]]),
        )
        # A uniform unit pattern reads 0 dBi in every direction.
        assert _gain(CouplingAwareAntenna(data), 30.0, phi_query) == pytest.approx(0.0, abs=1e-9)

    def test_cut_grid_closing_row_is_the_mirrored_first_cut(self) -> None:
        """(theta, phi0 + 180) reads the phi0 cut at -theta."""
        theta_grid = np.array([-60.0, -30.0, 0.0, 30.0, 60.0])
        patterns = np.ones((1, 5, 2), dtype=complex)
        patterns[0, 1, 0] = 0.25  # theta = -30 on the phi = 0 cut
        data = CouplingData(
            coupling_matrix=np.zeros((1, 1), dtype=complex),
            element_patterns=patterns,
            theta_grid_deg=theta_grid,
            phi_grid_deg=np.array([0.0, 90.0]),
            freq_hz=10e9,
            array_positions_m=np.array([[0.0, 0.0]]),
        )
        ant = CouplingAwareAntenna(data)
        assert _gain(ant, 30.0, 180.0) == pytest.approx(20.0 * math.log10(0.25), abs=1e-9)
        # Halfway between the phi = 90 cut (1.0) and the closing row (0.25).
        assert _gain(ant, 30.0, 135.0) == pytest.approx(20.0 * math.log10(0.625), abs=1e-9)

    @pytest.mark.parametrize(
        "theta_grid, phi_grid, phi_query",
        [
            (np.linspace(-30.0, 90.0, 9), np.linspace(0.0, 180.0, 5), 270.0),
            (np.linspace(-5.0, 90.0, 20), np.arange(0.0, 356.0, 5.0), 357.0),
        ],
    )
    def test_signed_theta_without_a_mirror_range_is_not_folded(
        self, theta_grid: np.ndarray, phi_grid: np.ndarray, phi_query: float
    ) -> None:
        """Folding (60, phi) to (-60, phi - 180) needs -60 on the grid."""
        data = CouplingData(
            coupling_matrix=np.zeros((1, 1), dtype=complex),
            element_patterns=np.ones((1, theta_grid.size, phi_grid.size), dtype=complex),
            theta_grid_deg=theta_grid,
            phi_grid_deg=phi_grid,
            freq_hz=10e9,
            array_positions_m=np.array([[0.0, 0.0]]),
        )
        assert _gain(CouplingAwareAntenna(data), 60.0, phi_query) == pytest.approx(0.0, abs=1e-9)

    def test_misaligned_theta_cut_grid_under_half_a_turn_rejected(self) -> None:
        theta_grid = np.array([-60.0, -20.0, 0.0, 30.0, 60.0])  # mirrors the range, not the samples
        data = CouplingData(
            coupling_matrix=np.zeros((1, 1), dtype=complex),
            element_patterns=np.ones((1, 5, 2), dtype=complex),
            theta_grid_deg=theta_grid,
            phi_grid_deg=np.array([0.0, 90.0]),
            freq_hz=10e9,
            array_positions_m=np.array([[0.0, 0.0]]),
        )
        with pytest.raises(ValueError, match="symmetric"):
            CouplingAwareAntenna(data)

    def test_interpolates_between_grid_points(self) -> None:
        patterns = np.ones((2, 4, 5), dtype=complex)
        patterns[:, 1, :] = 0.5  # theta = 30 deg
        ant = CouplingAwareAntenna(_two_element(np.zeros((2, 2), dtype=complex), patterns))
        # Single-element amplitude halfway between theta 0 (1.0) and 30 (0.5)
        # is 0.75; at broadside both elements add in phase.
        g = _gain(ant, 15.0, 90.0)
        assert g == pytest.approx(10.0 * math.log10(2.0 * 0.75**2), abs=1e-6)

    def test_vectorized_matches_scalar_and_is_fast(self) -> None:
        rng = np.random.default_rng(0)
        n = 16
        theta_grid = np.linspace(0.0, 90.0, 19)
        phi_grid = np.linspace(0.0, 360.0, 25)
        patterns = rng.uniform(0.5, 1.0, (n, theta_grid.size, phi_grid.size)) * np.exp(
            1j * rng.uniform(0, 0.3, (n, theta_grid.size, phi_grid.size))
        )
        xy = np.array([[0.015 * (i % 4), 0.015 * (i // 4)] for i in range(n)])
        data = CouplingData(
            coupling_matrix=0.05 * rng.standard_normal((n, n)).astype(complex),
            element_patterns=patterns,
            theta_grid_deg=theta_grid,
            phi_grid_deg=phi_grid,
            freq_hz=10e9,
            array_positions_m=xy,
        )
        ant = CouplingAwareAntenna(data, steering_el_deg=10.0)
        theta = rng.uniform(0.0, 80.0, 5000)
        phi = rng.uniform(0.0, 360.0, 5000)
        t0 = time.perf_counter()
        g = ant.gain_dbi(theta, phi, 10e9)
        elapsed = time.perf_counter() - t0
        assert g.shape == (5000,)
        assert elapsed < 1.0
        for i in (0, 1234, 4999):
            assert g[i] == pytest.approx(_gain(ant, theta[i], phi[i]), abs=1e-9)


class TestFrequency:
    def test_far_off_frequency_warns_once(self) -> None:
        ant = CouplingAwareAntenna(_two_element(np.zeros((2, 2), dtype=complex)))
        with pytest.warns(UserWarning, match="frequency"):
            ant.gain_dbi(np.array([0.0]), np.array([0.0]), 12e9)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ant.gain_dbi(np.array([0.0]), np.array([0.0]), 12e9)
            ant.gain_dbi(np.array([0.0]), np.array([0.0]), 10.02e9)

    def test_array_factor_uses_the_operating_frequency(self) -> None:
        ant = CouplingAwareAntenna(_two_element(np.zeros((2, 2), dtype=complex)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g10 = _gain(ant, 60.0, 0.0)
            g12 = ant.gain_dbi(np.array([60.0]), np.array([0.0]), 12e9)[0]

        # Element spacing 0.015 m: kd sin(60) differs between 10 and 12 GHz.
        def af(f_hz: float) -> float:
            k = 2 * math.pi * f_hz / 299_792_458.0
            psi = k * 0.015 * math.sin(math.radians(60.0))
            return 10.0 * math.log10(abs(1 + np.exp(1j * psi)) ** 2 / 2.0)

        assert g10 == pytest.approx(af(10e9), abs=1e-9)
        assert g12 == pytest.approx(af(12e9), abs=1e-9)
