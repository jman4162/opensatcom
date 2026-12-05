"""Link geometry: which end is on the ground, look angles, antenna-frame angles.

The link engine works from the geometry seen at the ground terminal
(elevation, azimuth and slant range to the space terminal). Each antenna,
however, takes angles in its own frame (``theta`` off its boresight,
``phi`` about it). This module converts between the two using each
antenna's :class:`~opensatcom.core.models.AntennaPointing`.

The space-end conversion uses a spherical Earth of mean radius, consistent
with :func:`~opensatcom.geometry.slant.slant_range_m`; look angles from
terminal positions use WGS84.
"""

from __future__ import annotations

import math

import numpy as np

from opensatcom.core.constants import EARTH_RADIUS_M
from opensatcom.core.models import AntennaPointing, LinkInputs, Terminal
from opensatcom.geometry.frames import geodetic_to_ecef, look_angles

_TRACK = AntennaPointing("track")
_NADIR = AntennaPointing("nadir")


def ground_terminal(inputs: LinkInputs) -> Terminal:
    """The ground end: the receiver on a downlink, the transmitter on an uplink.

    Parameters
    ----------
    inputs : LinkInputs
        Link configuration.

    Returns
    -------
    Terminal
        The ground terminal.
    """
    return inputs.rx_terminal if inputs.scenario.direction == "downlink" else inputs.tx_terminal


def space_terminal(inputs: LinkInputs) -> Terminal:
    """The space end: the transmitter on a downlink, the receiver on an uplink.

    Parameters
    ----------
    inputs : LinkInputs
        Link configuration.

    Returns
    -------
    Terminal
        The space terminal.
    """
    return inputs.tx_terminal if inputs.scenario.direction == "downlink" else inputs.rx_terminal


def terminal_look_angles(inputs: LinkInputs) -> tuple[float, float, float]:
    """Elevation, azimuth and slant range from the ground to the space terminal.

    Both terminals' geodetic positions are placed on WGS84.

    Parameters
    ----------
    inputs : LinkInputs
        Link configuration.

    Returns
    -------
    tuple of float
        ``(elev_deg, az_deg, range_m)`` at the ground terminal.
    """
    ground = ground_terminal(inputs)
    space = space_terminal(inputs)
    target = geodetic_to_ecef(space.lat_deg, space.lon_deg, space.alt_m)
    az, el, rng = look_angles(target, ground.lat_deg, ground.lon_deg, ground.alt_m)
    return float(el), float(az), float(rng)


def off_nadir_deg(elev_deg: float, range_m: float, ground_alt_m: float) -> float:
    """Angle at the satellite between nadir and the ground terminal.

    Parameters
    ----------
    elev_deg : float
        Elevation of the satellite seen from the ground terminal.
    range_m : float
        Slant range in metres.
    ground_alt_m : float
        Ground terminal altitude in metres.

    Returns
    -------
    float
        Off-nadir angle in degrees.
    """
    r_g = EARTH_RADIUS_M + ground_alt_m
    el = math.radians(elev_deg)
    r_s = math.sqrt(r_g**2 + range_m**2 + 2.0 * r_g * range_m * math.sin(el))
    return math.degrees(math.asin(min(1.0, r_g * math.cos(el) / r_s)))


def _bearing_from_subsatellite_point(
    ground: Terminal, elev_deg: float, az_deg: float, eta_deg: float
) -> float:
    """Bearing (clockwise from north) from the sub-satellite point to the ground."""
    psi = math.radians(90.0 - elev_deg - eta_deg)
    if abs(psi) < 1e-12:
        return 0.0
    lat_g = math.radians(ground.lat_deg)
    az = math.radians(az_deg)
    lat_s = math.asin(
        math.sin(lat_g) * math.cos(psi) + math.cos(lat_g) * math.sin(psi) * math.cos(az)
    )
    dlon_s = math.atan2(
        math.sin(az) * math.sin(psi) * math.cos(lat_g),
        math.cos(psi) - math.sin(lat_g) * math.sin(lat_s),
    )
    dlon = -dlon_s  # ground longitude relative to the sub-satellite point
    bearing = math.atan2(
        math.sin(dlon) * math.cos(lat_g),
        math.cos(lat_s) * math.sin(lat_g) - math.sin(lat_s) * math.cos(lat_g) * math.cos(dlon),
    )
    return math.degrees(bearing) % 360.0


def _enu(az_deg: float, el_deg: float) -> np.ndarray:
    az, el = math.radians(az_deg), math.radians(el_deg)
    return np.array([math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), math.sin(el)])


def _fixed_ground_angles(
    pointing: AntennaPointing, elev_deg: float, az_deg: float
) -> tuple[float, float]:
    los = _enu(az_deg, elev_deg)
    z = _enu(pointing.boresight_az_deg, pointing.boresight_el_deg)
    up = np.array([0.0, 0.0, 1.0])
    x = up - float(up @ z) * z
    if np.linalg.norm(x) < 1e-9:
        x = np.array([0.0, 1.0, 0.0])  # zenith boresight: x toward north
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    theta = math.degrees(math.acos(max(-1.0, min(1.0, float(los @ z)))))
    phi = math.degrees(math.atan2(float(los @ y), float(los @ x))) % 360.0
    return theta, phi


def antenna_angles(
    inputs: LinkInputs, end: str, elev_deg: float, az_deg: float, range_m: float
) -> tuple[float, float]:
    """Antenna-frame ``(theta, phi)`` toward the other terminal for one end.

    Parameters
    ----------
    inputs : LinkInputs
        Link configuration.
    end : str
        ``"tx"`` or ``"rx"``.
    elev_deg, az_deg : float
        Elevation and azimuth of the space terminal seen from the ground.
    range_m : float
        Slant range in metres.

    Returns
    -------
    tuple of float
        ``(theta_deg, phi_deg)`` in that antenna's frame.

    Raises
    ------
    ValueError
        For ``"nadir"`` on a ground antenna or ``"fixed"`` on a space antenna.
    """
    terminal = inputs.tx_terminal if end == "tx" else inputs.rx_terminal
    pointing = inputs.tx_pointing if end == "tx" else inputs.rx_pointing
    ground = ground_terminal(inputs)
    on_ground = terminal is ground
    if pointing is None:
        pointing = _TRACK if on_ground else _NADIR

    if pointing.mode == "track":
        return 0.0, 0.0
    if on_ground:
        if pointing.mode == "nadir":
            raise ValueError(
                f"{end} antenna is on the ground terminal '{terminal.name}': "
                "'nadir' pointing applies to space terminals only"
            )
        return _fixed_ground_angles(pointing, elev_deg, az_deg)
    if pointing.mode == "fixed":
        raise ValueError(
            f"{end} antenna is on the space terminal '{terminal.name}': use 'nadir' pointing "
            "and steer the beam inside the antenna model"
        )
    eta = off_nadir_deg(elev_deg, range_m, ground.alt_m)
    bearing = _bearing_from_subsatellite_point(ground, elev_deg, az_deg, eta)
    # Payload-grid convention: phi from east toward north (az offsets east,
    # el offsets north), so phi = 90 deg - bearing.
    return eta, (90.0 - bearing) % 360.0


def ground_point_from_off_nadir(
    off_nadir_deg: float, sat_alt_m: float, ground_alt_m: float = 0.0
) -> tuple[float, float]:
    """Ground elevation and slant range of the point seen ``off_nadir_deg`` off nadir.

    Spherical Earth of mean radius; the near-side intersection.

    Parameters
    ----------
    off_nadir_deg : float
        Angle at the satellite between nadir and the line of sight.
    sat_alt_m : float
        Satellite altitude in metres.
    ground_alt_m : float, optional
        Height of the ground point in metres.

    Returns
    -------
    tuple of float
        ``(elev_deg, range_m)``: elevation of the satellite seen from the
        ground point, and the slant range.

    Raises
    ------
    ValueError
        If the line of sight misses the Earth (beyond the limb).
    """
    r_s = EARTH_RADIUS_M + sat_alt_m
    r_g = EARTH_RADIUS_M + ground_alt_m
    eta = math.radians(abs(off_nadir_deg))
    cos_el = r_s * math.sin(eta) / r_g
    if cos_el > 1.0:
        limb = math.degrees(math.asin(r_g / r_s))
        raise ValueError(
            f"off-nadir angle {off_nadir_deg:.3f} deg is beyond the Earth's limb "
            f"({limb:.3f} deg from this altitude)"
        )
    el = math.acos(cos_el)
    gamma = math.pi / 2.0 - el - eta
    rng = math.sqrt(max(r_s**2 + r_g**2 - 2.0 * r_s * r_g * math.cos(gamma), 0.0))
    return math.degrees(el), rng


def elevation_from_off_nadir_and_range(
    off_nadir_deg: float, range_m: float, ground_alt_m: float = 0.0
) -> float:
    """Ground elevation for a line of sight with a given off-nadir angle and length.

    Parameters
    ----------
    off_nadir_deg : float
        Angle at the satellite between nadir and the line of sight.
    range_m : float
        Slant range in metres.
    ground_alt_m : float, optional
        Height of the ground point in metres.

    Returns
    -------
    float
        Elevation in degrees.

    Raises
    ------
    ValueError
        If no ground point at that range lies along that direction.
    """
    r_g = EARTH_RADIUS_M + ground_alt_m
    eta = math.radians(abs(off_nadir_deg))
    disc = r_g**2 - (range_m * math.sin(eta)) ** 2
    if disc < 0.0:
        raise ValueError(
            f"no ground point {range_m:.0f} m away at {off_nadir_deg:.3f} deg off nadir"
        )
    r_s = range_m * math.cos(eta) + math.sqrt(disc)
    return math.degrees(math.acos(min(1.0, r_s * math.sin(eta) / r_g)))
