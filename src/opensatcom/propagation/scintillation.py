"""ITU-R P.618-13 tropospheric scintillation fade depth (section 2.4.1)."""

from __future__ import annotations

import math
import warnings

from opensatcom.core.models import PropagationConditions

_TURBULENCE_HEIGHT_M = 1000.0
_P_MIN_PCT = 0.01
_P_MAX_PCT = 50.0


def p618_scintillation_sigma_db(
    f_ghz: float,
    elev_deg: float,
    antenna_diameter_m: float,
    antenna_efficiency: float,
    wet_refractivity: float,
) -> float:
    """Standard deviation of the scintillation amplitude, P.618-13 steps 3-7.

    Parameters
    ----------
    f_ghz : float
        Frequency in GHz.
    elev_deg : float
        Elevation angle in degrees (the method needs >= 5 deg).
    antenna_diameter_m : float
        Physical antenna diameter.
    antenna_efficiency : float
        Aperture efficiency.
    wet_refractivity : float
        Median wet term of surface refractivity, N_wet (P.453).

    Returns
    -------
    float
        Sigma in dB.
    """
    sin_t = math.sin(math.radians(elev_deg))
    sigma_ref = 3.6e-3 + 1e-4 * wet_refractivity
    path_m = 2.0 * _TURBULENCE_HEIGHT_M / (math.sqrt(sin_t**2 + 2.35e-4) + sin_t)
    d_eff = math.sqrt(antenna_efficiency) * antenna_diameter_m
    x = 1.22 * d_eff**2 * f_ghz / path_m
    if x >= 7.0:
        return 0.0
    g_sq = 3.86 * (x**2 + 1.0) ** (11.0 / 12.0) * math.sin(
        11.0 / 6.0 * math.atan2(1.0, x)
    ) - 7.08 * x ** (5.0 / 6.0)
    g = math.sqrt(max(g_sq, 0.0))
    return float(sigma_ref * f_ghz ** (7.0 / 12.0) * g / sin_t**1.2)


def p618_time_percentage_factor(p_pct: float) -> float:
    """Time-percentage factor a(p), P.618-13 step 8 (0.01 % < p <= 50 %)."""
    lp = math.log10(p_pct)
    return float(-0.061 * lp**3 + 0.072 * lp**2 - 1.71 * lp + 3.0)


class ScintillationLoss:
    """ITU-R P.618-13 scintillation fade depth exceeded for ``1 - availability``.

    The method covers elevations of 5 deg and above and 0.01 % < p <= 50 %;
    lower elevations are evaluated at 5 deg and ``p`` is clamped, each with a
    warning.

    Parameters
    ----------
    availability_target : float
        Target link availability (e.g. 0.99 for 99 %).
    antenna_diameter_m : float, optional
        Ground antenna diameter (default 1.0 m); larger apertures average
        the turbulence out.
    antenna_efficiency : float, optional
        Aperture efficiency (default 0.5).
    wet_refractivity : float, optional
        Median wet term of surface refractivity N_wet from ITU-R P.453
        (default 50, a temperate value; maps range from about 20 in dry
        climates to over 120 in the humid tropics).
    """

    def __init__(
        self,
        availability_target: float = 0.99,
        antenna_diameter_m: float = 1.0,
        antenna_efficiency: float = 0.5,
        wet_refractivity: float = 50.0,
    ) -> None:
        self.availability_target = availability_target
        self.antenna_diameter_m = antenna_diameter_m
        self.antenna_efficiency = antenna_efficiency
        self.wet_refractivity = wet_refractivity
        self._warned: set[str] = set()

    def _warn_once(self, key: str, message: str) -> None:
        if key not in self._warned:
            warnings.warn(message, RuntimeWarning, stacklevel=3)
            self._warned.add(key)

    def total_path_loss_db(
        self,
        f_hz: float,
        elev_deg: float,
        range_m: float,
        cond: PropagationConditions,
    ) -> float:
        """Scintillation fade depth in dB.

        Parameters
        ----------
        f_hz : float
            Carrier frequency in Hz.
        elev_deg : float
            Elevation angle in degrees.
        range_m : float
            Slant range in metres (unused).
        cond : PropagationConditions
            ``availability_target`` overrides the constructor value if set.

        Returns
        -------
        float
            Fade depth in dB (0.0 below 1 GHz).
        """
        f_ghz = f_hz / 1e9
        if f_ghz < 1.0:
            return 0.0
        avail = (
            cond.availability_target
            if cond.availability_target is not None
            else self.availability_target
        )
        p_pct = round(100.0 * (1.0 - avail), 12)
        if not _P_MIN_PCT <= p_pct <= _P_MAX_PCT:
            clamped = min(max(p_pct, _P_MIN_PCT), _P_MAX_PCT)
            self._warn_once(
                "p",
                f"P.618 scintillation covers 0.01 % to 50 % exceedance; availability "
                f"{avail} gives {p_pct:.4g} %, using {clamped} %",
            )
            p_pct = clamped
        elev = elev_deg
        if elev < 5.0:
            self._warn_once(
                "elev",
                f"P.618 section 2.4.1 scintillation needs elevation >= 5 deg; "
                f"evaluating {elev_deg:.3g} deg at 5 deg",
            )
            elev = 5.0
        sigma = p618_scintillation_sigma_db(
            f_ghz, elev, self.antenna_diameter_m, self.antenna_efficiency, self.wet_refractivity
        )
        return float(max(p618_time_percentage_factor(p_pct) * sigma, 0.0))
