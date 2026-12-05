"""Tests for antenna models."""

import warnings

import numpy as np
import pytest

from opensatcom.antenna.pam import PamArrayAntenna
from opensatcom.antenna.parametric import ParametricAntenna


class TestParametricAntenna:
    def test_fixed_gain(self) -> None:
        ant = ParametricAntenna(gain_dbi=35.0)
        theta = np.array([0.0, 30.0, 60.0])
        phi = np.array([0.0, 0.0, 0.0])
        gains = ant.gain_dbi(theta, phi, 19.7e9)
        np.testing.assert_allclose(gains, 35.0)

    def test_eirp(self) -> None:
        ant = ParametricAntenna(gain_dbi=35.0)
        from opensatcom.core.units import w_to_dbw

        eirp = ant.eirp_dbw(0.0, 0.0, 19.7e9, 200.0)
        assert eirp == pytest.approx(w_to_dbw(200.0) + 35.0)

    def test_default_gain_is_zero(self) -> None:
        ant = ParametricAntenna()
        theta = np.array([0.0])
        phi = np.array([0.0])
        gains = ant.gain_dbi(theta, phi, 1e9)
        assert gains[0] == pytest.approx(0.0)


class TestPamArrayAntenna:
    def test_positive_gain(self) -> None:
        ant = PamArrayAntenna(nx=16, ny=16, dx_lambda=0.5, dy_lambda=0.5)
        theta = np.array([0.0])
        phi = np.array([0.0])
        gains = ant.gain_dbi(theta, phi, 19.7e9)
        assert gains[0] > 0.0

    def test_gain_scales_with_aperture(self) -> None:
        small = PamArrayAntenna(nx=4, ny=4, dx_lambda=0.5, dy_lambda=0.5)
        large = PamArrayAntenna(nx=16, ny=16, dx_lambda=0.5, dy_lambda=0.5)
        theta = np.array([0.0])
        phi = np.array([0.0])
        g_small = small.gain_dbi(theta, phi, 19.7e9)[0]
        g_large = large.gain_dbi(theta, phi, 19.7e9)[0]
        # 16x16 vs 4x4 → 16x more area → ~12 dB more gain
        assert g_large - g_small == pytest.approx(12.04, rel=1e-2)

    def test_16x16_known_gain(self) -> None:
        # D = 4*pi*16*0.5*16*0.5 = 4*pi*64 ≈ 804.2 → ~29.05 dBi
        import math

        ant = PamArrayAntenna(nx=16, ny=16, dx_lambda=0.5, dy_lambda=0.5)
        expected_dbi = 10.0 * math.log10(4.0 * math.pi * 64.0)
        theta = np.array([0.0])
        phi = np.array([0.0])
        assert ant.gain_dbi(theta, phi, 19.7e9)[0] == pytest.approx(expected_dbi, rel=1e-6)


class TestPamArrayAntennaWithPhasedArrayModeling:
    """Pattern-shaping tests; require the real phased-array-modeling package.

    The wrapper used to `import pam`, a name phased-array-modeling has never
    exported (its import name is `phased_array`), so the binding could never
    succeed and every call silently took the analytic fallback. These tests
    exist so that regression cannot come back: they bind against the real
    package and assert behavior the fallback cannot produce.
    """

    pa = pytest.importorskip("phased_array", reason="requires the 'pam' extra")

    def test_binds_to_phased_array_modeling(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ant = PamArrayAntenna(nx=8, ny=8)
        assert ant._pa is not None

    def test_tracking_beam_returns_peak_less_projected_aperture(self) -> None:
        """steering=None models a flat array that scans onto the target."""
        ant = PamArrayAntenna(nx=16, ny=16)
        theta = np.array([0.0, 30.0, 60.0])
        gains = ant.gain_dbi(theta, np.zeros(3), 19.7e9)
        expected = ant._peak_gain_dbi + 10.0 * np.log10(np.cos(np.radians(theta)))
        assert np.allclose(gains, expected)

    def test_pattern_falls_off_boresight(self) -> None:
        """The fallback returns peak gain everywhere; a fixed beam cannot."""
        ant = PamArrayAntenna(nx=16, ny=16, dx_lambda=0.5, dy_lambda=0.5, steering=(0.0, 0.0))
        theta = np.array([0.0, 10.0, 30.0])
        phi = np.zeros(3)
        gains = ant.gain_dbi(theta, phi, 19.7e9)
        assert gains[0] == pytest.approx(ant._peak_gain_dbi, abs=1e-9)
        assert gains[1] < gains[0] - 3.0
        assert gains[2] < gains[0] - 10.0

    def test_uniform_first_sidelobe_near_minus_13(self) -> None:
        """Uniform illumination has a -13.2 dB first sidelobe."""
        ant = PamArrayAntenna(nx=16, ny=16, dx_lambda=0.5, dy_lambda=0.5, steering=(0.0, 0.0))
        theta = np.linspace(0.0, 30.0, 3001)
        phi = np.zeros_like(theta)
        rel = ant.gain_dbi(theta, phi, 19.7e9) - ant._peak_gain_dbi

        # First local maximum after the first null.
        peaks = [
            i
            for i in range(1, len(rel) - 1)
            if rel[i] >= rel[i - 1] and rel[i] >= rel[i + 1] and theta[i] > 1.0
        ]
        assert rel[peaks[0]] == pytest.approx(-13.2, abs=0.3)

    @staticmethod
    def _peak_sidelobe_db(ant: PamArrayAntenna) -> float:
        """Highest local maximum other than the main beam, relative to peak.

        Local-maximum detection, never a hand-set angular cutoff: the main
        lobe widens with taper, so any fixed cutoff eventually sits on the
        main-lobe skirt and reports the skirt instead of a sidelobe.
        """
        theta = np.linspace(0.0, 60.0, 6001)
        phi = np.zeros_like(theta)
        rel = ant.gain_dbi(theta, phi, 19.7e9) - ant._peak_gain_dbi
        peaks = [
            float(rel[i])
            for i in range(1, len(rel) - 1)
            if rel[i] >= rel[i - 1] and rel[i] >= rel[i + 1] and rel[i] < -0.5
        ]
        return max(peaks)

    def test_taylor_taper_lowers_sidelobes_and_peak(self) -> None:
        uniform = PamArrayAntenna(nx=16, ny=16, steering=(0.0, 0.0))
        tapered = PamArrayAntenna(nx=16, ny=16, taper=("taylor", -30), steering=(0.0, 0.0))

        u_sll = self._peak_sidelobe_db(uniform)
        t_sll = self._peak_sidelobe_db(tapered)

        assert u_sll == pytest.approx(-13.2, abs=0.5)
        assert t_sll < u_sll - 5.0
        # Taper efficiency reduces the peak gain.
        assert tapered._peak_gain_dbi < uniform._peak_gain_dbi

    def test_steering_moves_the_peak(self) -> None:
        ant = PamArrayAntenna(nx=16, ny=16, steering=(20.0, 0.0))
        theta = np.linspace(0.0, 40.0, 4001)
        phi = np.zeros_like(theta)
        gains = ant.gain_dbi(theta, phi, 19.7e9)
        assert theta[int(np.argmax(gains))] == pytest.approx(20.0, abs=0.2)

    def test_eirp_uses_directional_gain(self) -> None:
        """With a fixed beam, EIRP off the beam must reflect the pattern."""
        ant = PamArrayAntenna(nx=16, ny=16, steering=(0.0, 0.0))
        on = ant.eirp_dbw(0.0, 0.0, 19.7e9, tx_power_w=10.0)
        off = ant.eirp_dbw(30.0, 0.0, 19.7e9, tx_power_w=10.0)
        assert on == pytest.approx(10.0 + ant._peak_gain_dbi, abs=1e-6)
        assert off < on - 10.0
