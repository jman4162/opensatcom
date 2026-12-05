"""Beam datamodel for multi-beam payloads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from opensatcom.antenna.angles import grid_to_antenna_angles
from opensatcom.core.models import POLARIZATIONS

if TYPE_CHECKING:
    from opensatcom.core.protocols import AntennaModel


@dataclass(frozen=True)
class Beam:
    """A single satellite beam with its own antenna pattern.

    Parameters
    ----------
    beam_id : str
        Unique identifier for this beam.
    az_deg : float
        Beam centre as a grid azimuth offset from the payload boresight (deg).
    el_deg : float
        Beam centre as a grid elevation offset from the payload boresight (deg).
    tx_power_w : float
        Transmit power allocated to this beam in watts.
    antenna : AntennaModel
        Antenna model describing the beam's radiation pattern.
    channel : int, optional
        Frequency colour. Only beams on the same channel interfere with
        each other; adjacent-channel leakage is not modeled. Default 0
        (every beam co-channel, full frequency reuse).
    polarization : str or None, optional
        Beam polarization (``"RHCP"``, ``"LHCP"``, ``"H"``, ``"V"``); None
        uses the scenario polarization. A cross-polar interferer is
        attenuated by the interference model's isolation.
    """

    beam_id: str
    az_deg: float
    el_deg: float
    tx_power_w: float
    antenna: AntennaModel
    channel: int = 0
    polarization: str | None = None

    def __post_init__(self) -> None:
        if self.polarization is not None:
            pol = self.polarization.upper().strip()
            if pol not in POLARIZATIONS:
                raise ValueError(
                    f"beam {self.beam_id!r}: polarization must be one of "
                    f"{sorted(POLARIZATIONS)}, got {self.polarization!r}"
                )
            object.__setattr__(self, "polarization", pol)

    def gain_toward_dbi(self, az_deg: float, el_deg: float, f_hz: float) -> float:
        """Evaluate beam antenna gain toward a specific direction.

        Parameters
        ----------
        az_deg : float
            Target grid azimuth offset from the payload boresight (deg).
        el_deg : float
            Target grid elevation offset from the payload boresight (deg).
        f_hz : float
            Frequency (Hz).

        Returns
        -------
        float
            Gain in dBi toward the specified direction. The grid offsets
            are converted to the antenna frame with
            :func:`~opensatcom.antenna.angles.grid_to_antenna_angles`.
        """
        theta, phi = grid_to_antenna_angles(az_deg, el_deg)
        return float(self.antenna.gain_dbi(np.atleast_1d(theta), np.atleast_1d(phi), f_hz)[0])

    def eirp_toward_dbw(self, az_deg: float, el_deg: float, f_hz: float) -> float:
        """EIRP toward a specific direction.

        Parameters
        ----------
        az_deg : float
            Target azimuth in degrees.
        el_deg : float
            Target elevation in degrees.
        f_hz : float
            Frequency in Hz.

        Returns
        -------
        float
            EIRP in dBW toward the specified direction.
        """
        gain = self.gain_toward_dbi(az_deg, el_deg, f_hz)
        from opensatcom.core.units import w_to_dbw

        return w_to_dbw(self.tx_power_w) + gain
