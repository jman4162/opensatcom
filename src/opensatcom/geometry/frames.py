"""Reference frames: WGS84 geodetic, ECEF, ENU look angles and TEME.

SGP4 returns positions in TEME (true equator, mean equinox), a quasi-
inertial frame. Rotating TEME about z by Greenwich mean sidereal time
(IAU-82) gives the pseudo Earth-fixed frame (PEF); polar motion, a few
metres at the surface, is neglected, so PEF is used as ECEF here.

Angles are in degrees at the public interface, distances in metres,
velocities in m/s. Functions accept a single vector ``(3,)`` or an array
``(N, 3)``.
"""

from __future__ import annotations

import math

import numpy as np

from opensatcom.core.constants import EARTH_ROTATION_RAD_S, WGS84_A_M, WGS84_F

__all__ = [
    "WGS84_A_M",
    "WGS84_B_M",
    "WGS84_E2",
    "ecef_to_enu",
    "geodetic_to_ecef",
    "gmst_rad",
    "julian_date",
    "look_angles",
    "teme_to_ecef",
]

WGS84_B_M: float = WGS84_A_M * (1.0 - WGS84_F)
"""WGS84 semi-minor axis (m)."""

WGS84_E2: float = WGS84_F * (2.0 - WGS84_F)
"""WGS84 first eccentricity squared."""


def julian_date(
    year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: float = 0.0
) -> tuple[float, float]:
    """Julian date of a Gregorian calendar instant, split for precision.

    Parameters
    ----------
    year, month, day : int
        Calendar date (1900 to 2100).
    hour, minute : int, optional
        Time of day.
    second : float, optional
        Seconds, fractional allowed (may be negative or exceed 60).

    Returns
    -------
    tuple of float
        ``(jd, fr)``: ``jd`` ends in .5 (the preceding midnight) and ``fr``
        is the day fraction, so ``jd + fr`` is the Julian date.
    """
    jd = (
        367.0 * year
        - math.floor(7 * (year + math.floor((month + 9) / 12.0)) * 0.25)
        + math.floor(275 * month / 9.0)
        + day
        + 1721013.5
    )
    fr = (second + minute * 60.0 + hour * 3600.0) / 86400.0
    return jd, fr


def gmst_rad(jd_ut1: float | np.ndarray, fr: float | np.ndarray = 0.0) -> np.ndarray | float:
    """Greenwich mean sidereal time, IAU-82 model.

    Parameters
    ----------
    jd_ut1 : float or numpy.ndarray
        Julian date in UT1 (whole part, or the full date).
    fr : float or numpy.ndarray, optional
        Day fraction added to ``jd_ut1``.

    Returns
    -------
    float or numpy.ndarray
        GMST in radians, in [0, 2 pi).
    """
    jd = np.asarray(jd_ut1, dtype=float) + np.asarray(fr, dtype=float)
    t = (jd - 2451545.0) / 36525.0
    seconds = (
        67310.54841
        + (876600.0 * 3600.0 + 8640184.812866) * t
        + 0.093104 * t**2
        - 6.2e-6 * t**3
    )
    theta = np.mod(np.mod(seconds, 86400.0) * (2.0 * math.pi / 86400.0), 2.0 * math.pi)
    return float(theta) if theta.ndim == 0 else theta


def teme_to_ecef(
    r_teme_m: np.ndarray,
    v_teme_mps: np.ndarray,
    jd_ut1: float | np.ndarray,
    fr: float | np.ndarray = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate TEME position and velocity into the Earth-fixed frame.

    ``r_ecef = R3(gmst) r_teme`` and ``v_ecef = R3(gmst) v_teme - w x r_ecef``
    (Vallado et al., AIAA 2006-6753, polar motion neglected).

    Parameters
    ----------
    r_teme_m : numpy.ndarray
        TEME position(s) in metres, shape ``(3,)`` or ``(N, 3)``.
    v_teme_mps : numpy.ndarray
        TEME velocity(ies) in m/s, same shape.
    jd_ut1 : float or numpy.ndarray
        Julian date(s) in UT1, scalar or shape ``(N,)``.
    fr : float or numpy.ndarray, optional
        Day fraction(s) added to ``jd_ut1``.

    Returns
    -------
    tuple of numpy.ndarray
        Earth-fixed position (m) and velocity (m/s), same shapes as input.
    """
    r = np.asarray(r_teme_m, dtype=float)
    v = np.asarray(v_teme_mps, dtype=float)
    theta = np.asarray(gmst_rad(jd_ut1, fr), dtype=float)
    c = np.cos(theta)
    s = np.sin(theta)
    x = c * r[..., 0] + s * r[..., 1]
    y = -s * r[..., 0] + c * r[..., 1]
    r_ecef = np.stack([x, y, r[..., 2]], axis=-1)
    vx = c * v[..., 0] + s * v[..., 1] + EARTH_ROTATION_RAD_S * y
    vy = -s * v[..., 0] + c * v[..., 1] - EARTH_ROTATION_RAD_S * x
    v_ecef = np.stack([vx, vy, v[..., 2]], axis=-1)
    return r_ecef, v_ecef


def geodetic_to_ecef(lat_deg: float, lon_deg: float, alt_m: float) -> np.ndarray:
    """WGS84 geodetic coordinates to ECEF.

    Parameters
    ----------
    lat_deg : float
        Geodetic latitude in degrees.
    lon_deg : float
        Longitude in degrees (positive east).
    alt_m : float
        Height above the ellipsoid in metres.

    Returns
    -------
    numpy.ndarray
        ECEF position ``(3,)`` in metres.
    """
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat = math.sin(lat)
    n = WGS84_A_M / math.sqrt(1.0 - WGS84_E2 * sin_lat**2)
    x = (n + alt_m) * math.cos(lat) * math.cos(lon)
    y = (n + alt_m) * math.cos(lat) * math.sin(lon)
    z = (n * (1.0 - WGS84_E2) + alt_m) * sin_lat
    return np.array([x, y, z])


def ecef_to_enu(vec_ecef: np.ndarray, lat_deg: float, lon_deg: float) -> np.ndarray:
    """Rotate an ECEF vector (difference) into local East-North-Up axes.

    Parameters
    ----------
    vec_ecef : numpy.ndarray
        Vector(s) in ECEF axes, shape ``(3,)`` or ``(N, 3)``. Pass a
        position difference or a velocity, not an absolute position.
    lat_deg : float
        Geodetic latitude of the local origin in degrees.
    lon_deg : float
        Longitude of the local origin in degrees.

    Returns
    -------
    numpy.ndarray
        ENU components, same shape as input.
    """
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sl, cl = math.sin(lat), math.cos(lat)
    so, co = math.sin(lon), math.cos(lon)
    rot = np.array(
        [
            [-so, co, 0.0],
            [-sl * co, -sl * so, cl],
            [cl * co, cl * so, sl],
        ]
    )
    enu: np.ndarray = np.asarray(vec_ecef, dtype=float) @ rot.T
    return enu


def look_angles(
    target_ecef_m: np.ndarray,
    station_lat_deg: float,
    station_lon_deg: float,
    station_alt_m: float,
) -> tuple[np.ndarray | float, np.ndarray | float, np.ndarray | float]:
    """Azimuth, elevation and range from a WGS84 station to ECEF target(s).

    Elevation is measured from the station's geodetic horizon; azimuth is
    clockwise from north in [0, 360).

    Parameters
    ----------
    target_ecef_m : numpy.ndarray
        Target ECEF position(s), shape ``(3,)`` or ``(N, 3)``.
    station_lat_deg, station_lon_deg : float
        Station geodetic latitude and longitude in degrees.
    station_alt_m : float
        Station height above the ellipsoid in metres.

    Returns
    -------
    tuple
        ``(az_deg, el_deg, range_m)``, scalars or arrays of shape ``(N,)``.
    """
    station = geodetic_to_ecef(station_lat_deg, station_lon_deg, station_alt_m)
    enu = ecef_to_enu(
        np.asarray(target_ecef_m, dtype=float) - station, station_lat_deg, station_lon_deg
    )
    e, n, u = enu[..., 0], enu[..., 1], enu[..., 2]
    rng = np.sqrt(e**2 + n**2 + u**2)
    el = np.degrees(np.arctan2(u, np.hypot(e, n)))
    az = np.mod(np.degrees(np.arctan2(e, n)), 360.0)
    if rng.ndim == 0:
        return float(az), float(el), float(rng)
    return az, el, rng
