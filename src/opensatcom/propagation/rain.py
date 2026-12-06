"""ITU-R P.618-13 rain attenuation with P.838-3 and P.839-2 inputs."""

from __future__ import annotations

import math
import warnings

from opensatcom.core.models import PropagationConditions

# ITU-R P.838-3 regression coefficients: (a_j, b_j, c_j) Gaussian terms,
# then (m, c) for the linear term in log10(f).
_KH_TERMS = [
    (-5.33980, -0.10008, 1.13098),
    (-0.35351, 1.26970, 0.45400),
    (-0.23789, 0.86036, 0.15354),
    (-0.94158, 0.64552, 0.16817),
]
_KH_LIN = (-0.18961, 0.71147)
_KV_TERMS = [
    (-3.80595, 0.56934, 0.81061),
    (-3.44965, -0.22911, 0.51059),
    (-0.39902, 0.73042, 0.11899),
    (0.50167, 1.07319, 0.27195),
]
_KV_LIN = (-0.16398, 0.63297)
_AH_TERMS = [
    (-0.14318, 1.82442, -0.55187),
    (0.29591, 0.77564, 0.19822),
    (0.32177, 0.63773, 0.13164),
    (-5.37610, -0.96230, 1.47828),
    (16.1721, -3.29980, 3.43990),
]
_AH_LIN = (0.67849, -1.95537)
_AV_TERMS = [
    (-0.07771, 2.33840, -0.76284),
    (0.56727, 0.95545, 0.54039),
    (-0.20238, 1.14520, 0.26809),
    (-48.2991, 0.791669, 0.116226),
    (48.5833, 0.791459, 0.116479),
]
_AV_LIN = (-0.053739, 0.83433)

#: ITU-R P.837-1 rain rate exceeded for 0.01 % of the time (mm/h) by climate region.
P837_R001_MM_PER_HR: dict[str, float] = {
    "A": 8.0,
    "B": 12.0,
    "C": 15.0,
    "D": 19.0,
    "E": 22.0,
    "F": 28.0,
    "G": 30.0,
    "H": 32.0,
    "J": 35.0,
    "K": 42.0,
    "L": 60.0,
    "M": 63.0,
    "N": 95.0,
    "P": 145.0,
    "Q": 115.0,
}

_EFFECTIVE_EARTH_RADIUS_KM = 8500.0
_P_MIN_PCT = 0.001
_P_MAX_PCT = 5.0


def _p838_term(
    log_f: float, terms: list[tuple[float, float, float]], lin: tuple[float, float]
) -> float:
    total = sum(a * math.exp(-(((log_f - b) / c) ** 2)) for a, b, c in terms)
    return total + lin[0] * log_f + lin[1]


def p838_coefficients(f_ghz: float) -> tuple[float, float, float, float]:
    """ITU-R P.838-3 coefficients for horizontal and vertical polarization.

    Parameters
    ----------
    f_ghz : float
        Frequency in GHz, 1 to 1000.

    Returns
    -------
    tuple of float
        ``(k_H, alpha_H, k_V, alpha_V)``.

    Raises
    ------
    ValueError
        If ``f_ghz`` is outside 1 to 1000 GHz.
    """
    if not 1.0 <= f_ghz <= 1000.0:
        raise ValueError(f"ITU-R P.838-3 covers 1 to 1000 GHz, got {f_ghz} GHz")
    log_f = math.log10(f_ghz)
    k_h = 10.0 ** _p838_term(log_f, _KH_TERMS, _KH_LIN)
    k_v = 10.0 ** _p838_term(log_f, _KV_TERMS, _KV_LIN)
    a_h = _p838_term(log_f, _AH_TERMS, _AH_LIN)
    a_v = _p838_term(log_f, _AV_TERMS, _AV_LIN)
    return k_h, a_h, k_v, a_v


def rain_specific_attenuation_coefficients(
    f_ghz: float, elev_deg: float, tilt_deg: float
) -> tuple[float, float]:
    """P.838-3 ``k`` and ``alpha`` for a path elevation and polarization tilt.

    Parameters
    ----------
    f_ghz : float
        Frequency in GHz.
    elev_deg : float
        Path elevation angle in degrees.
    tilt_deg : float
        Polarization tilt relative to the horizontal in degrees (0 = H,
        90 = V, 45 = circular).

    Returns
    -------
    tuple of float
        ``(k, alpha)`` such that the specific attenuation is ``k R^alpha``.
    """
    k_h, a_h, k_v, a_v = p838_coefficients(f_ghz)
    geom = math.cos(math.radians(elev_deg)) ** 2 * math.cos(math.radians(2.0 * tilt_deg))
    k = (k_h + k_v + (k_h - k_v) * geom) / 2.0
    alpha = (k_h * a_h + k_v * a_v + (k_h * a_h - k_v * a_v) * geom) / (2.0 * k)
    return k, alpha


def rain_height_km(lat_deg: float) -> float:
    """Mean annual rain height above sea level, ITU-R P.839-2 latitude formula.

    Parameters
    ----------
    lat_deg : float
        Station latitude in degrees.

    Returns
    -------
    float
        Rain height ``h_R = h_0 + 0.36`` km.
    """
    if lat_deg > 23.0:
        h0 = 5.0 - 0.075 * (lat_deg - 23.0)
    elif lat_deg >= -21.0:
        h0 = 5.0
    elif lat_deg >= -71.0:
        h0 = 5.0 + 0.1 * (lat_deg + 21.0)
    else:
        h0 = 0.0
    return h0 + 0.36


def p618_rain_attenuation_db(
    f_ghz: float,
    elev_deg: float,
    r001_mm_per_hr: float,
    p_pct: float,
    lat_deg: float,
    station_alt_km: float,
    rain_height_km: float,
    tilt_deg: float,
) -> float:
    """Rain attenuation exceeded for ``p_pct`` % of an average year, P.618-13 2.2.1.1.

    Parameters
    ----------
    f_ghz : float
        Frequency in GHz.
    elev_deg : float
        Elevation angle in degrees (clamped to >= 0).
    r001_mm_per_hr : float
        Rain rate exceeded for 0.01 % of an average year.
    p_pct : float
        Exceedance percentage, 0.001 to 5.
    lat_deg : float
        Station latitude in degrees.
    station_alt_km : float
        Station height above mean sea level in km.
    rain_height_km : float
        Rain height above mean sea level in km.
    tilt_deg : float
        Polarization tilt in degrees.

    Returns
    -------
    float
        Attenuation in dB.
    """
    dh = rain_height_km - station_alt_km
    if r001_mm_per_hr <= 0.0 or dh <= 0.0:
        return 0.0
    elev = max(elev_deg, 0.0)
    theta = math.radians(elev)
    sin_t = math.sin(theta)
    cos_t = math.cos(theta)

    # Steps 2-3: slant and horizontal path below the rain height.
    if elev >= 5.0:
        l_s = dh / sin_t
    else:
        l_s = 2.0 * dh / (math.sqrt(sin_t**2 + 2.0 * dh / _EFFECTIVE_EARTH_RADIUS_KM) + sin_t)
    l_g = l_s * cos_t

    # Step 5: specific attenuation.
    k, alpha = rain_specific_attenuation_coefficients(f_ghz, elev, tilt_deg)
    gamma_r = k * r001_mm_per_hr**alpha

    # Step 6: horizontal reduction factor.
    r001 = 1.0 / (
        1.0 + 0.78 * math.sqrt(l_g * gamma_r / f_ghz) - 0.38 * (1.0 - math.exp(-2.0 * l_g))
    )

    # Step 7: vertical adjustment factor.
    zeta = math.degrees(math.atan2(dh, l_g * r001))
    l_r = l_g * r001 / cos_t if zeta > elev else dh / sin_t
    abs_lat = abs(lat_deg)
    chi = 36.0 - abs_lat if abs_lat < 36.0 else 0.0
    v001 = 1.0 / (
        1.0
        + math.sqrt(sin_t)
        * (
            31.0 * (1.0 - math.exp(-(elev / (1.0 + chi)))) * math.sqrt(l_r * gamma_r) / f_ghz**2
            - 0.45
        )
    )

    # Steps 8-9: effective path length and the 0.01 % fade.
    a001 = gamma_r * l_r * v001
    if a001 <= 0.0:
        return 0.0

    # Step 10: scale to p.
    if p_pct >= 1.0 or abs_lat >= 36.0:
        beta = 0.0
    elif elev >= 25.0:
        beta = -0.005 * (abs_lat - 36.0)
    else:
        beta = -0.005 * (abs_lat - 36.0) + 1.8 - 4.25 * sin_t
    exponent = -(
        0.655 + 0.033 * math.log(p_pct) - 0.045 * math.log(a001) - beta * (1.0 - p_pct) * sin_t
    )
    return float(a001 * (p_pct / 0.01) ** exponent)


class RainAttenuationP618:
    """ITU-R P.618-13 rain attenuation exceeded for a fraction of the year.

    Specific attenuation follows P.838-3 (with the path elevation and
    polarization tilt), the rain height P.839-2's latitude formula, and the
    0.01 % fade is scaled to ``p = 100 (1 - availability)`` % with P.618-13
    step 10. The method is valid for 0.001 % <= p <= 5 %; outside that
    range ``p`` is clamped (with a warning). The step-10 scaling is used as
    written: when the 0.01 % fade exceeds about 90 dB (low elevation near
    the equator at Ka band and above) its exponent turns negative below
    p = 0.01 %, so a stricter target there gives a slightly smaller fade.

    Each input can be set on the constructor (defaults) or on the
    :class:`~opensatcom.core.models.PropagationConditions` passed per call,
    which takes precedence when set. The link engine fills the station and
    polarization fields of the conditions from the ground terminal and the
    scenario.

    Parameters
    ----------
    availability_target : float
        Target link availability (e.g. 0.99 for 99 %).
    rain_rate_mm_per_hr : float or None
        R0.01, the rain rate exceeded for 0.01 % of an average year.
    climate_region : str or None
        P.837-1 climate region giving R0.01 when no rain rate is set.
        With neither, the path is taken as rain-free (0 dB). A rate or
        region in the per-call conditions overrides both constructor
        values.
    station_lat_deg : float or None
        Station latitude; 45 deg when unset everywhere.
    station_alt_m : float or None
        Station height above sea level; 0 m when unset everywhere.
    polarization_tilt_deg : float or None
        Polarization tilt; 45 deg (circular) when unset everywhere.
    rain_height_km : float or None
        Override of the P.839-2 rain height.
    """

    def __init__(
        self,
        availability_target: float = 0.99,
        rain_rate_mm_per_hr: float | None = None,
        climate_region: str | None = None,
        station_lat_deg: float | None = None,
        station_alt_m: float | None = None,
        polarization_tilt_deg: float | None = None,
        rain_height_km: float | None = None,
    ) -> None:
        _check_region(climate_region)
        self.availability_target = availability_target
        self._rain_rate = rain_rate_mm_per_hr
        self._climate_region = climate_region
        self._station_lat_deg = station_lat_deg
        self._station_alt_m = station_alt_m
        self._tilt_deg = polarization_tilt_deg
        self._rain_height_km = rain_height_km
        self._warned_p = False

    def _r001(self, cond: PropagationConditions) -> float | None:
        # Per-call conditions first (rate, then region), then the
        # constructor's (rate, then region).
        for rate, region in (
            (cond.rain_rate_mm_per_hr, cond.climate_region),
            (self._rain_rate, self._climate_region),
        ):
            if rate is not None:
                return rate
            if region is not None:
                _check_region(region)
                return P837_R001_MM_PER_HR[region.upper()]
        return None

    def total_path_loss_db(
        self,
        f_hz: float,
        elev_deg: float,
        range_m: float,
        cond: PropagationConditions,
    ) -> float:
        """Rain attenuation in dB exceeded for ``1 - availability`` of the year.

        Parameters
        ----------
        f_hz : float
            Carrier frequency in Hz.
        elev_deg : float
            Elevation angle at the ground station in degrees.
        range_m : float
            Slant range in metres (unused; the path is set by geometry).
        cond : PropagationConditions
            Per-call conditions; set fields override the constructor.

        Returns
        -------
        float
            Rain attenuation in dB (0.0 below 1 GHz or with no rain input).
        """
        f_ghz = f_hz / 1e9
        if f_ghz < 1.0:
            return 0.0
        r001 = self._r001(cond)
        if r001 is None or r001 <= 0.0:
            return 0.0

        availability = (
            cond.availability_target
            if cond.availability_target is not None
            else self.availability_target
        )
        # Round away float noise such as 100 * (1 - 0.95) = 5.000000000000004.
        p_pct = round(100.0 * (1.0 - availability), 12)
        if not _P_MIN_PCT <= p_pct <= _P_MAX_PCT:
            clamped = min(max(p_pct, _P_MIN_PCT), _P_MAX_PCT)
            if not self._warned_p:
                warnings.warn(
                    f"ITU-R P.618 rain scaling is valid for 0.001 % to 5 % exceedance; "
                    f"availability {availability} gives {p_pct:.4g} %, using {clamped} %",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._warned_p = True
            p_pct = clamped

        lat = _first(cond.station_lat_deg, self._station_lat_deg, 45.0)
        alt_m = _first(cond.station_alt_m, self._station_alt_m, 0.0)
        tilt = _first(cond.polarization_tilt_deg, self._tilt_deg, 45.0)
        h_r = self._rain_height_km if self._rain_height_km is not None else rain_height_km(lat)
        return p618_rain_attenuation_db(f_ghz, elev_deg, r001, p_pct, lat, alt_m / 1e3, h_r, tilt)


def _first(*values: float | None) -> float:
    for v in values:
        if v is not None:
            return v
    raise ValueError("no value")


def _check_region(region: str | None) -> None:
    if region is not None and region.upper() not in P837_R001_MM_PER_HR:
        raise ValueError(
            f"Unknown ITU-R P.837 climate region '{region}'; "
            f"expected one of {', '.join(P837_R001_MM_PER_HR)}"
        )
