"""ITU-R P.676-10 Annex 2 gaseous attenuation on an Earth-space path.

Annex 2 gives closed-form approximations of the oxygen and water-vapour
specific attenuations (1 to 350 GHz) and of their equivalent heights. The
slant-path attenuation is ``(gamma_o h_o + gamma_w h_w) / sin(theta)`` for
elevations of 5 deg and above, and the curved-path form with ``F(x)`` below.
Surface meteorology defaults to the standard atmosphere: 1013.25 hPa,
288.15 K and 7.5 g/m^3 of water vapour.
"""

from __future__ import annotations

import math

from opensatcom.core.models import PropagationConditions

_RE_KM = 8500.0


def _phi(rp: float, rt: float, a: float, b: float, c: float, d: float) -> float:
    return float(rp**a * rt**b * math.exp(c * (1.0 - rp) + d * (1.0 - rt)))


def specific_attenuation_dry_db_per_km(
    f_ghz: float, pressure_hpa: float = 1013.25, temperature_k: float = 288.15
) -> float:
    """Dry-air (oxygen) specific attenuation, P.676-10 Annex 2 section 1.

    Parameters
    ----------
    f_ghz : float
        Frequency in GHz, 1 to 350.
    pressure_hpa : float, optional
        Surface pressure in hPa.
    temperature_k : float, optional
        Surface temperature in K.

    Returns
    -------
    float
        Specific attenuation in dB/km.
    """
    f = f_ghz
    rp = pressure_hpa / 1013.0
    rt = 288.0 / temperature_k
    if f <= 54.0:
        xi1 = _phi(rp, rt, 0.0717, -1.8132, 0.0156, -1.6515)
        xi2 = _phi(rp, rt, 0.5146, -4.6368, -0.1921, -5.7416)
        xi3 = _phi(rp, rt, 0.3414, -6.5851, 0.2130, -8.5854)
        return float(
            (
                (7.2 * rt**2.8) / (f**2 + 0.34 * rp**2 * rt**1.6)
                + (0.62 * xi3) / ((54.0 - f) ** (1.16 * xi1) + 0.83 * xi2)
            )
            * f**2
            * rp**2
            * 1e-3
        )

    g54 = 2.192 * _phi(rp, rt, 1.8286, -1.9487, 0.4051, -2.8509)
    g58 = 12.59 * _phi(rp, rt, 1.0045, 3.5610, 0.1588, 1.2834)
    g60 = 15.00 * _phi(rp, rt, 0.9003, 4.1335, 0.0427, 1.6088)
    g62 = 14.28 * _phi(rp, rt, 0.9886, 3.4176, 0.1827, 1.3429)
    g64 = 6.819 * _phi(rp, rt, 1.4320, 0.6258, 0.3177, -0.5914)
    g66 = 1.908 * _phi(rp, rt, 2.0717, -4.1404, 0.4910, -4.8718)
    if f <= 60.0:
        return math.exp(
            math.log(g54) / 24.0 * (f - 58.0) * (f - 60.0)
            - math.log(g58) / 8.0 * (f - 54.0) * (f - 60.0)
            + math.log(g60) / 12.0 * (f - 54.0) * (f - 58.0)
        )
    if f <= 62.0:
        return g60 + (g62 - g60) * (f - 60.0) / 2.0
    if f <= 66.0:
        return math.exp(
            math.log(g62) / 8.0 * (f - 64.0) * (f - 66.0)
            - math.log(g64) / 4.0 * (f - 62.0) * (f - 66.0)
            + math.log(g66) / 8.0 * (f - 62.0) * (f - 64.0)
        )
    if f <= 120.0:
        xi4 = _phi(rp, rt, -0.0112, 0.0092, -0.1033, -0.0009)
        xi5 = _phi(rp, rt, 0.2705, -2.7192, -0.3016, -4.1033)
        xi6 = _phi(rp, rt, 0.2445, -5.9191, 0.0422, -8.0719)
        xi7 = _phi(rp, rt, -0.1833, 6.5589, -0.2402, 6.131)
        return float(
            (
                3.02e-4 * rt**3.5
                + (0.283 * rt**3.8) / ((f - 118.75) ** 2 + 2.91 * rp**2 * rt**1.6)
                + (0.502 * xi6 * (1.0 - 0.0163 * xi7 * (f - 66.0)))
                / ((f - 66.0) ** (1.4346 * xi4) + 1.15 * xi5)
            )
            * f**2
            * rp**2
            * 1e-3
        )
    delta = -0.00306 * _phi(rp, rt, 3.211, -14.94, 1.583, -16.37)
    return float(
        (
            3.02e-4 / (1.0 + 1.9e-5 * f**1.5)
            + (0.283 * rt**0.3) / ((f - 118.75) ** 2 + 2.91 * rp**2 * rt**1.6)
        )
        * f**2
        * rp**2
        * rt**3.5
        * 1e-3
        + delta
    )


def specific_attenuation_wet_db_per_km(
    f_ghz: float,
    rho_g_m3: float,
    pressure_hpa: float = 1013.25,
    temperature_k: float = 288.15,
) -> float:
    """Water-vapour specific attenuation, P.676-10 Annex 2 section 1.

    Parameters
    ----------
    f_ghz : float
        Frequency in GHz, 1 to 350.
    rho_g_m3 : float
        Surface water-vapour density in g/m^3.
    pressure_hpa : float, optional
        Surface pressure in hPa.
    temperature_k : float, optional
        Surface temperature in K.

    Returns
    -------
    float
        Specific attenuation in dB/km.
    """
    f = f_ghz
    rp = pressure_hpa / 1013.0
    rt = 288.0 / temperature_k
    eta1 = 0.955 * rp * rt**0.68 + 0.006 * rho_g_m3
    eta2 = 0.735 * rp * rt**0.5 + 0.0353 * rt**4 * rho_g_m3

    def g(fi: float) -> float:
        return 1.0 + ((f - fi) / (f + fi)) ** 2

    terms = (
        3.98 * eta1 * math.exp(2.23 * (1 - rt)) / ((f - 22.235) ** 2 + 9.42 * eta1**2) * g(22.0)
        + 11.96 * eta1 * math.exp(0.70 * (1 - rt)) / ((f - 183.310) ** 2 + 11.14 * eta1**2)
        + 0.081 * eta1 * math.exp(6.44 * (1 - rt)) / ((f - 321.226) ** 2 + 6.29 * eta1**2)
        + 3.660 * eta1 * math.exp(1.60 * (1 - rt)) / ((f - 325.153) ** 2 + 9.22 * eta1**2)
        + 25.37 * eta1 * math.exp(1.09 * (1 - rt)) / (f - 380.000) ** 2
        + 17.40 * eta1 * math.exp(1.46 * (1 - rt)) / (f - 448.000) ** 2
        + 844.6 * eta1 * math.exp(0.17 * (1 - rt)) / (f - 557.000) ** 2 * g(557.0)
        + 290.0 * eta1 * math.exp(0.41 * (1 - rt)) / (f - 752.000) ** 2 * g(752.0)
        + 8.3328e4 * eta2 * math.exp(0.99 * (1 - rt)) / (f - 1780.00) ** 2 * g(1780.0)
    )
    return float(terms * f**2 * rt**2.5 * rho_g_m3 * 1e-4)


def equivalent_heights_km(f_ghz: float, pressure_hpa: float = 1013.25) -> tuple[float, float]:
    """Oxygen and water-vapour equivalent heights, P.676-10 Annex 2 section 2.

    Parameters
    ----------
    f_ghz : float
        Frequency in GHz.
    pressure_hpa : float, optional
        Surface pressure in hPa.

    Returns
    -------
    tuple of float
        ``(h_o, h_w)`` in km.
    """
    f = f_ghz
    rp = pressure_hpa / 1013.25
    t1 = (
        4.64
        / (1.0 + 0.066 * rp**-2.3)
        * math.exp(-(((f - 59.7) / (2.87 + 12.4 * math.exp(-7.9 * rp))) ** 2))
    )
    t2 = 0.14 * math.exp(2.12 * rp) / ((f - 118.75) ** 2 + 0.031 * math.exp(2.2 * rp))
    t3 = (
        0.0114
        / (1.0 + 0.14 * rp**-2.6)
        * f
        * (-0.0247 + 0.0001 * f + 1.61e-6 * f**2)
        / (1.0 - 0.0169 * f + 4.1e-5 * f**2 + 3.2e-7 * f**3)
    )
    h_o = 6.1 / (1.0 + 0.17 * rp**-1.1) * (1.0 + t1 + t2 + t3)
    if f < 70.0:
        h_o = min(h_o, 10.7 * rp**0.3)
    sigma_w = 1.013 / (1.0 + math.exp(-8.6 * (rp - 0.57)))
    h_w = 1.66 * (
        1.0
        + 1.39 * sigma_w / ((f - 22.235) ** 2 + 2.56 * sigma_w)
        + 3.37 * sigma_w / ((f - 183.31) ** 2 + 4.69 * sigma_w)
        + 1.58 * sigma_w / ((f - 325.1) ** 2 + 2.89 * sigma_w)
    )
    return h_o, h_w


def _f_curved(x: float) -> float:
    return 1.0 / (0.661 * x + 0.339 * math.sqrt(x**2 + 5.51))


class GaseousAbsorptionP676:
    """ITU-R P.676-10 Annex 2 slant-path gaseous attenuation.

    Parameters
    ----------
    water_vapor_density_g_m3 : float
        Surface water vapour density in g/m^3. Default 7.5 g/m^3
        (standard mid-latitude).
    pressure_hpa : float, optional
        Surface pressure in hPa (default 1013.25).
    temperature_k : float, optional
        Surface temperature in K (default 288.15).
    """

    def __init__(
        self,
        water_vapor_density_g_m3: float = 7.5,
        pressure_hpa: float = 1013.25,
        temperature_k: float = 288.15,
    ) -> None:
        self.rho = water_vapor_density_g_m3
        self.pressure_hpa = pressure_hpa
        self.temperature_k = temperature_k

    def total_path_loss_db(
        self,
        f_hz: float,
        elev_deg: float,
        range_m: float,
        cond: PropagationConditions,
    ) -> float:
        """Gaseous attenuation in dB along the slant path.

        Parameters
        ----------
        f_hz : float
            Carrier frequency in Hz.
        elev_deg : float
            Elevation angle at the ground station in degrees (clamped to >= 0).
        range_m : float
            Slant range in metres (unused; the path is set by geometry).
        cond : PropagationConditions
            Environmental conditions (unused; meteorology is set at construction).

        Returns
        -------
        float
            Oxygen plus water-vapour attenuation in dB (0.0 below 1 GHz).

        Raises
        ------
        ValueError
            Above 350 GHz, the limit of Annex 2.
        """
        f_ghz = f_hz / 1e9
        if f_ghz < 1.0:
            return 0.0
        if f_ghz > 350.0:
            raise ValueError(f"P.676-10 Annex 2 covers 1 to 350 GHz, got {f_ghz} GHz")
        gamma_o = specific_attenuation_dry_db_per_km(f_ghz, self.pressure_hpa, self.temperature_k)
        gamma_w = specific_attenuation_wet_db_per_km(
            f_ghz, self.rho, self.pressure_hpa, self.temperature_k
        )
        h_o, h_w = equivalent_heights_km(f_ghz, self.pressure_hpa)
        elev = max(elev_deg, 0.0)
        theta = math.radians(elev)
        if elev >= 5.0:
            return (gamma_o * h_o + gamma_w * h_w) / math.sin(theta)
        tan_t = math.tan(theta)
        return (
            math.sqrt(_RE_KM)
            / math.cos(theta)
            * (
                gamma_o * math.sqrt(h_o) * _f_curved(tan_t * math.sqrt(_RE_KM / h_o))
                + gamma_w * math.sqrt(h_w) * _f_curved(tan_t * math.sqrt(_RE_KM / h_w))
            )
        )
