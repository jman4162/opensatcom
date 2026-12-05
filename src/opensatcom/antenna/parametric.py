"""Parametric antenna with fixed gain."""

from __future__ import annotations

import numpy as np

from opensatcom.antenna.angles import projected_aperture_loss_db
from opensatcom.core.units import w_to_dbw

SCAN_LOSS_MODELS = ("none", "cosine")


class ParametricAntenna:
    """Fixed-gain antenna model (e.g., parabolic dish or specified gain).

    Useful for quick link budgets where the antenna pattern is not the
    focus. With ``scan_loss_model="none"`` the gain is the same in every
    direction; ``"cosine"`` models an electronically scanned planar aperture
    whose gain falls with the projected area, ``10 log10(cos theta)``, where
    ``theta`` is the angle off the antenna boresight.

    Parameters
    ----------
    gain_dbi : float
        Boresight gain in dBi (default 0.0).
    scan_loss_model : {"none", "cosine"}
        Scan-loss model (default ``"none"``).

    Raises
    ------
    ValueError
        For an unknown ``scan_loss_model``.

    Examples
    --------
    >>> ant = ParametricAntenna(gain_dbi=36.0)
    >>> float(ant.gain_dbi(np.array([30.0]), np.array([0.0]), 12e9)[0])
    36.0
    """

    def __init__(self, gain_dbi: float = 0.0, scan_loss_model: str = "none") -> None:
        if scan_loss_model not in SCAN_LOSS_MODELS:
            raise ValueError(
                f"unknown scan_loss_model {scan_loss_model!r}; expected one of {SCAN_LOSS_MODELS}"
            )
        self._gain_dbi = gain_dbi
        self._scan_loss_model = scan_loss_model

    def gain_dbi(
        self, theta_deg: np.ndarray, phi_deg: np.ndarray, f_hz: float
    ) -> np.ndarray:
        """Return the gain toward antenna-frame directions.

        Parameters
        ----------
        theta_deg : numpy.ndarray
            Angles off the antenna boresight in degrees.
        phi_deg : numpy.ndarray
            Angles about the boresight in degrees (unused).
        f_hz : float
            Carrier frequency in Hz (unused).

        Returns
        -------
        numpy.ndarray
            Gain in dBi, same shape as *theta_deg*.
        """
        theta = np.asarray(theta_deg, dtype=float)
        gain = np.full_like(theta, self._gain_dbi, dtype=float)
        if self._scan_loss_model == "cosine":
            gain = gain + projected_aperture_loss_db(theta)
        return gain

    def eirp_dbw(
        self, theta_deg: float, phi_deg: float, f_hz: float, tx_power_w: float
    ) -> float:
        """Compute EIRP in a given direction.

        Parameters
        ----------
        theta_deg : float
            Angle off the antenna boresight in degrees.
        phi_deg : float
            Angle about the boresight in degrees.
        f_hz : float
            Carrier frequency in Hz (unused).
        tx_power_w : float
            Transmit power in watts.

        Returns
        -------
        float
            EIRP in dBW (``Ptx_dBW + G_dBi``).
        """
        g = float(self.gain_dbi(np.array([theta_deg]), np.array([phi_deg]), f_hz)[0])
        return w_to_dbw(tx_power_w) + g
