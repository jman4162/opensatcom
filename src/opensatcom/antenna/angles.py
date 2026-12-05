"""Angle conventions shared by the antenna models.

Every :class:`~opensatcom.core.protocols.AntennaModel` takes directions in
its own frame: ``theta`` is the angle off the antenna boresight and ``phi``
the angle about it, both in degrees.

Multi-beam payloads describe beam centres and coverage points as angular
grid offsets ``(az, el)`` from the payload boresight (nadir for a
satellite). :func:`grid_to_antenna_angles` maps those offsets into the
antenna frame with the azimuthal-equidistant convention: ``theta`` is the
offset's length and ``phi`` its direction, measured from the ``az`` axis.
For a nadir-pointing payload (see
:class:`~opensatcom.core.models.AntennaPointing`) ``az`` offsets point
east and ``el`` offsets point north.
"""

from __future__ import annotations

import numpy as np


def grid_to_antenna_angles(
    az_deg: np.ndarray | float, el_deg: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray]:
    """Convert payload grid offsets to antenna-frame angles.

    Parameters
    ----------
    az_deg, el_deg : array_like
        Angular offsets from the payload boresight, in degrees.

    Returns
    -------
    tuple of numpy.ndarray
        ``(theta_deg, phi_deg)``: off-boresight angle and the angle about
        boresight from the ``az`` axis, in degrees.
    """
    az = np.asarray(az_deg, dtype=float)
    el = np.asarray(el_deg, dtype=float)
    theta = np.hypot(az, el)
    phi = np.degrees(np.arctan2(el, az))
    return theta, phi


def angular_separation_deg(
    theta1_deg: np.ndarray | float,
    phi1_deg: np.ndarray | float,
    theta2_deg: np.ndarray | float,
    phi2_deg: np.ndarray | float,
) -> np.ndarray:
    """Angle between two antenna-frame directions (spherical law of cosines).

    Parameters
    ----------
    theta1_deg, phi1_deg, theta2_deg, phi2_deg : array_like
        Directions in degrees.

    Returns
    -------
    numpy.ndarray
        Separation in degrees.
    """
    t1 = np.radians(np.asarray(theta1_deg, dtype=float))
    t2 = np.radians(np.asarray(theta2_deg, dtype=float))
    dphi = np.radians(np.asarray(phi1_deg, dtype=float) - np.asarray(phi2_deg, dtype=float))
    # Haversine form: accurate for the small separations inside a beam.
    h = np.sin((t1 - t2) / 2.0) ** 2 + np.sin(t1) * np.sin(t2) * np.sin(dphi / 2.0) ** 2
    return np.asarray(np.degrees(2.0 * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))))


def projected_aperture_loss_db(theta_deg: np.ndarray | float) -> np.ndarray:
    """Scan loss of a planar aperture: ``10 log10(cos theta)``.

    Directions at or behind the aperture plane get -60 dB.

    Parameters
    ----------
    theta_deg : array_like
        Angle off the aperture normal, in degrees.

    Returns
    -------
    numpy.ndarray
        Loss in dB (zero or negative).
    """
    c = np.cos(np.radians(np.asarray(theta_deg, dtype=float)))
    return np.asarray(10.0 * np.log10(np.maximum(c, 1e-6)))
