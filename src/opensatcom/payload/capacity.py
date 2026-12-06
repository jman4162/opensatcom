"""Capacity map computation — evaluates interference across a payload grid."""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING

import numpy as np

from opensatcom.antenna.angles import angular_separation_deg, grid_to_antenna_angles
from opensatcom.core.models import PropagationConditions, Terminal
from opensatcom.core.protocols import AntennaModel
from opensatcom.link.geometry import elevation_from_off_nadir_and_range, ground_point_from_off_nadir
from opensatcom.payload.beammap import BeamMap, BeamMapPoint
from opensatcom.payload.beamset import BeamSet
from opensatcom.payload.interference import SimpleInterferenceModel

if TYPE_CHECKING:
    from opensatcom.modem.modem import ModemModel


def _select_serving_beam(
    beamset: BeamSet,
    az_deg: float,
    el_deg: float,
    f_hz: float,
    strategy: str,
) -> str:
    """Select which beam serves a given grid point.

    Parameters
    ----------
    beamset : BeamSet
        The multi-beam payload.
    az_deg, el_deg : float
        Grid point as a payload grid offset, in degrees.
    f_hz : float
        Frequency in Hz.
    strategy : str
        ``"max_gain"`` or ``"nearest"`` (smallest angle to the beam centre).
    """
    if strategy == "nearest":
        theta, phi = grid_to_antenna_angles(az_deg, el_deg)
        best_id = ""
        best_dist = float("inf")
        for beam in beamset:
            bt, bp = grid_to_antenna_angles(beam.az_deg, beam.el_deg)
            d = float(angular_separation_deg(theta, phi, bt, bp))
            if d < best_dist:
                best_dist = d
                best_id = beam.beam_id
        return best_id
    best_id = ""
    best_gain = -float("inf")
    for beam in beamset:
        g = beam.gain_toward_dbi(az_deg, el_deg, f_hz)
        if g > best_gain:
            best_gain = g
            best_id = beam.beam_id
    return best_id


def compute_beam_map(
    beamset: BeamSet,
    grid_az_deg: np.ndarray,
    grid_el_deg: np.ndarray,
    rx_antenna: AntennaModel,
    rx_terminal: Terminal,
    range_m: float | None = None,
    cond: PropagationConditions | None = None,
    beam_selection: str = "max_gain",
    *,
    sat_alt_m: float | None = None,
    modem: ModemModel | None = None,
    model: SimpleInterferenceModel | None = None,
) -> BeamMap:
    """Compute a beam map (capacity/interference map) over a payload grid.

    Parameters
    ----------
    beamset : BeamSet
        Multi-beam payload.
    grid_az_deg, grid_el_deg : numpy.ndarray
        1-D arrays of payload grid offsets from nadir, in degrees (az
        east, el north; see :mod:`opensatcom.antenna.angles`).
    rx_antenna : AntennaModel
        Victim receive antenna (tracks the satellite).
    rx_terminal : Terminal
        Victim terminal (noise temperature and ground height).
    range_m : float or None
        A fixed slant range for every point. The propagation elevation at
        each point then follows from its off-nadir angle and this range;
        points with no ground intersection at that range are left out,
        with a warning. Give either this or ``sat_alt_m``.
    cond : PropagationConditions or None
        Propagation conditions (default: clear sky).
    beam_selection : str
        ``"max_gain"`` (default) or ``"nearest"``.
    sat_alt_m : float or None
        Satellite altitude: each point gets its own ground elevation and
        slant range from its off-nadir angle ``hypot(az, el)`` (spherical
        Earth). Points beyond the Earth's limb are left out, with a
        warning.
    modem : ModemModel or None
        Modem for throughput and ModCod selection at each point.
    model : SimpleInterferenceModel or None
        Interference model (default: 25 dB cross-polar isolation).

    Returns
    -------
    BeamMap
        One ``BeamMapPoint`` per visible (az, el) grid combination.

    Raises
    ------
    ValueError
        Unless exactly one of ``range_m`` and ``sat_alt_m`` is given.
    """
    if (range_m is None) == (sat_alt_m is None):
        raise ValueError("give exactly one of range_m (fixed range) and sat_alt_m")
    cond = cond if cond is not None else PropagationConditions()
    model = model or SimpleInterferenceModel()
    f_hz = beamset.scenario.freq_hz
    points: list[BeamMapPoint] = []
    off_earth = 0

    for az in grid_az_deg:
        for el in grid_el_deg:
            az_f = float(az)
            el_f = float(el)

            off_nadir = math.hypot(az_f, el_f)
            try:
                if sat_alt_m is not None:
                    ground_elev, point_range = ground_point_from_off_nadir(
                        off_nadir, sat_alt_m, rx_terminal.alt_m
                    )
                else:
                    assert range_m is not None
                    point_range = range_m
                    ground_elev = elevation_from_off_nadir_and_range(
                        off_nadir, range_m, rx_terminal.alt_m
                    )
            except ValueError:
                off_earth += 1
                continue

            serving_id = _select_serving_beam(beamset, az_f, el_f, f_hz, beam_selection)
            result = model.evaluate(
                beamset,
                serving_id,
                az_f,
                el_f,
                point_range,
                rx_antenna,
                rx_terminal,
                cond,
                ground_elev_deg=ground_elev,
                modem=modem,
            )
            points.append(BeamMapPoint(az_f, el_f, serving_id, result))

    if off_earth:
        where = (
            f"lie beyond the Earth's limb from {sat_alt_m:g} m"
            if sat_alt_m is not None
            else f"have no ground intersection at {range_m:g} m range"
        )
        warnings.warn(
            f"{off_earth} grid point(s) {where} and were left out of the beam map",
            UserWarning,
            stacklevel=2,
        )
    return BeamMap(points)
