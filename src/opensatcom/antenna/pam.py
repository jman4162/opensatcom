"""Phased-array antenna backed by phased-array-modeling, with analytic fallback."""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np

from opensatcom.antenna.angles import projected_aperture_loss_db
from opensatcom.core.units import lin_to_db10, w_to_dbw

_TAPER_2D = {
    "taylor": "taylor_taper_2d",
    "chebyshev": "chebyshev_taper_2d",
    "hamming": "hamming_taper_2d",
    "hanning": "hanning_taper_2d",
    "cosine": "cosine_taper_2d",
}


class PamArrayAntenna:
    """Planar phased-array antenna on an Nx-by-Ny rectangular lattice.

    Two beam modes:

    - ``steering=None`` (default): a *tracking* beam. The array steers its
      beam electronically onto whatever direction is being evaluated, so
      every direction returns the peak gain reduced by the projected-aperture
      scan loss ``10 log10(cos theta)``, theta measured from the array
      normal. This models a flat terminal that follows the satellite.
      Element-pattern rolloff beyond the projected aperture is not modeled.
    - ``steering=(theta0_deg, phi0_deg)``: a *fixed* beam. Angles passed to
      :meth:`gain_dbi` are then directions in the array's own frame, theta
      measured from the array normal, and the returned gain follows the real
      array factor of the tapered, steered lattice: peak at the steering
      direction, real sidelobe structure away from it. Requires
      `phased-array-modeling <https://pypi.org/project/phased-array-modeling/>`_
      (the ``pam`` extra).

    Without the package installed a fixed beam degrades to peak gain at all
    angles, with a warning: link budgets stay usable, pattern shaping is off.

    In all modes the broadside gain is the standard aperture estimate
    ``D = 4 * pi * Nx * dx * Ny * dy`` (spacings in wavelengths), reduced by
    the taper efficiency when a taper is synthesized. Both beam modes apply
    the ``cos theta`` projected-aperture factor (a ``cos theta`` power
    element pattern), so a beam scanned to theta has the directivity
    ``D cos theta`` of the aperture seen from that direction.

    Parameters
    ----------
    nx : int, optional
        Number of elements along the x-axis, by default 1.
    ny : int, optional
        Number of elements along the y-axis, by default 1.
    dx_lambda : float, optional
        Element spacing along x in wavelengths, by default 0.5.
    dy_lambda : float, optional
        Element spacing along y in wavelengths, by default 0.5.
    taper : tuple of (str, float), str, or None, optional
        Amplitude taper.  A name (``"uniform"``, ``"hamming"``, ``"hanning"``,
        ``"cosine"``) or a ``(name, sll_db)`` tuple for parameterised tapers
        (``("taylor", -25)``, ``("chebyshev", -30)``).  ``None`` means uniform
        illumination, by default None.
    steering : tuple of (float, float) or None, optional
        Fixed beam direction ``(theta_deg, phi_deg)`` in the array frame,
        theta measured from the array normal.  ``None`` means the beam tracks
        the evaluated direction, by default None.
    impairments : Any or None, optional
        Reserved for element-level impairment models. Currently unused and
        ignored with a warning if set, by default None.
    """

    def __init__(
        self,
        nx: int = 1,
        ny: int = 1,
        dx_lambda: float = 0.5,
        dy_lambda: float = 0.5,
        taper: tuple[str, float] | str | None = None,
        steering: tuple[float, float] | None = None,
        impairments: Any | None = None,
    ) -> None:
        self.nx = nx
        self.ny = ny
        self.dx_lambda = dx_lambda
        self.dy_lambda = dy_lambda
        self.taper = taper
        self.steering = steering
        self.impairments = impairments

        if impairments is not None:
            warnings.warn(
                "PamArrayAntenna does not model element impairments yet; "
                "the impairments argument is ignored.",
                stacklevel=2,
            )

        self._pa: Any | None = None
        try:
            import phased_array

            self._pa = phased_array
        except ImportError:
            warnings.warn(
                "phased-array-modeling not installed; PamArrayAntenna will return "
                "peak gain at all angles (no pattern shaping). Install the 'pam' "
                "extra for real array-factor patterns.",
                stacklevel=2,
            )

        taper_weights = self._taper_weights()
        # Taper efficiency: |sum(w)|^2 / (N * sum(|w|^2)); 1.0 for uniform.
        taper_eff = float(
            np.abs(np.sum(taper_weights)) ** 2
            / (taper_weights.size * np.sum(np.abs(taper_weights) ** 2))
        )

        # Peak gain: aperture estimate reduced by taper efficiency.
        aperture_lambda_sq = nx * dx_lambda * ny * dy_lambda
        self._peak_gain_lin = 4.0 * math.pi * aperture_lambda_sq * taper_eff
        self._peak_gain_dbi = lin_to_db10(self._peak_gain_lin)

        if self._pa is not None and steering is not None:
            # Geometry in units of wavelength: spacings are specified in
            # wavelengths, so with wavelength=1.0 and k=2*pi the array factor
            # is frequency-independent, which matches the parameterisation.
            geom = self._pa.create_rectangular_array(
                nx, ny, dx=dx_lambda, dy=dy_lambda, wavelength=1.0
            )
            self._k = 2.0 * math.pi
            self._x = geom.x
            self._y = geom.y
            self._weights = taper_weights.ravel().astype(complex) * self._pa.steering_vector(
                self._k, self._x, self._y, steering[0], steering[1]
            )
            # The array factor peaks at the steering direction, where every
            # element adds in phase: |AF_max| = sum of the taper amplitudes.
            self._af_max = float(np.sum(np.abs(taper_weights)))

    def _taper_weights(self) -> np.ndarray:
        """Amplitude taper as an (nx, ny) array; ones when uniform."""
        if self.taper is None or self.taper == "uniform":
            return np.ones((self.nx, self.ny))

        if isinstance(self.taper, tuple):
            name, sll_db = self.taper
        else:
            name, sll_db = self.taper, None

        if self._pa is None:
            # Fallback mode has no taper synthesis; peak gain then omits the
            # taper-efficiency reduction, which the docstring calls out.
            return np.ones((self.nx, self.ny))

        func_name = _TAPER_2D.get(name)
        if func_name is None:
            raise ValueError(
                f"unknown taper {name!r}; expected one of {sorted(_TAPER_2D)} or 'uniform'"
            )
        func = getattr(self._pa, func_name)
        if sll_db is not None:
            # The library convention is negative dB for sidelobe level.
            return np.asarray(func(self.nx, self.ny, sidelobe_dB=-abs(sll_db)))
        return np.asarray(func(self.nx, self.ny))

    def gain_dbi(self, theta_deg: np.ndarray, phi_deg: np.ndarray, f_hz: float) -> np.ndarray:
        """Gain in dBi at the requested directions.

        A tracking beam (``steering=None``) returns the peak gain for every
        direction.  A fixed beam returns the normalized array factor of the
        tapered, steered lattice referenced to the peak gain; angles are then
        directions in the array frame, theta measured from the array normal.

        Parameters
        ----------
        theta_deg : numpy.ndarray
            Angles in degrees (array-frame theta for a fixed beam).  Output
            shape matches this.
        phi_deg : numpy.ndarray
            Azimuth angles in degrees, broadcastable with ``theta_deg``.
        f_hz : float
            Operating frequency in hertz.  Unused: spacings are given in
            wavelengths, so the pattern is frequency-independent.

        Returns
        -------
        numpy.ndarray
            Gain values in dBi, same shape as ``theta_deg``.
        """
        theta_deg = np.asarray(theta_deg, dtype=float)
        scan_loss = projected_aperture_loss_db(theta_deg)
        if self._pa is None or self.steering is None:
            return np.asarray(self._peak_gain_dbi + scan_loss)

        theta = np.radians(theta_deg)
        phi = np.radians(np.broadcast_to(np.asarray(phi_deg, dtype=float), theta_deg.shape))
        af = self._pa.array_factor_vectorized(theta, phi, self._x, self._y, self._weights, self._k)
        normalized = (np.abs(af) / self._af_max) ** 2
        with np.errstate(divide="ignore"):
            return np.asarray(self._peak_gain_dbi + 10.0 * np.log10(normalized) + scan_loss)

    def eirp_dbw(self, theta_deg: float, phi_deg: float, f_hz: float, tx_power_w: float) -> float:
        """EIRP = Ptx(dBW) + G(dBi) toward the requested direction.

        Parameters
        ----------
        theta_deg : float
            Angle from boresight in degrees toward the target.
        phi_deg : float
            Azimuth angle in degrees toward the target.
        f_hz : float
            Operating frequency in hertz.
        tx_power_w : float
            Transmitter output power in watts (linear).

        Returns
        -------
        float
            EIRP in dBW.
        """
        gain = float(self.gain_dbi(np.asarray([theta_deg]), np.asarray([phi_deg]), f_hz)[0])
        return w_to_dbw(tx_power_w) + gain
