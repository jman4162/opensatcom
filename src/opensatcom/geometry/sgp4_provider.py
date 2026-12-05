"""SGP4/TLE trajectory provider for real orbital mechanics."""

from __future__ import annotations

import warnings
from datetime import datetime, timezone

import numpy as np

from opensatcom.core.constants import SPEED_OF_LIGHT_MPS
from opensatcom.core.models import StateECEF, Terminal
from opensatcom.geometry.frames import (
    geodetic_to_ecef,
    julian_date,
    look_angles,
    teme_to_ecef,
)
from opensatcom.world.providers import PrecomputedTrajectory


class SGP4TrajectoryProvider:
    """Trajectory provider using SGP4/TLE orbital propagation.

    Propagates a two-line element set with SGP4 (TEME output), rotates the
    states into the Earth-fixed frame with GMST (IAU-82), and computes
    look angles from a WGS84 ground station. UTC is used for UT1 (the
    difference is under 0.9 s, about 0.4 km of Earth rotation at GEO
    radius) and polar motion is neglected.

    Parameters
    ----------
    tle_line1 : str
        First line of the TLE.
    tle_line2 : str
        Second line of the TLE.
    ground_station : Terminal
        Ground station terminal with geodetic lat/lon and height above
        the WGS84 ellipsoid.
    epoch : datetime or None
        Instant of t = 0 in the simulation. Naive datetimes are taken as
        UTC. If None, the TLE epoch.

    Raises
    ------
    ImportError
        If the ``sgp4`` package is not installed.
    """

    def __init__(
        self,
        tle_line1: str,
        tle_line2: str,
        ground_station: Terminal,
        epoch: datetime | None = None,
    ) -> None:
        try:
            from sgp4.api import WGS72, Satrec
        except ImportError as exc:
            raise ImportError(
                "sgp4 package required for TLE trajectory provider. "
                "Install with: pip install 'opensatcom[orbit]'"
            ) from exc

        self._satellite = Satrec.twoline2rv(tle_line1, tle_line2, WGS72)
        self._gs = ground_station

        if epoch is None:
            self._jd0 = float(self._satellite.jdsatepoch)
            self._fr0 = float(self._satellite.jdsatepochF)
        else:
            if epoch.tzinfo is not None:
                epoch = epoch.astimezone(timezone.utc)
            self._jd0, self._fr0 = julian_date(
                epoch.year,
                epoch.month,
                epoch.day,
                epoch.hour,
                epoch.minute,
                epoch.second + epoch.microsecond / 1e6,
            )

    def _propagate_ecef(
        self, times_s: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """ECEF position (m), velocity (m/s) and SGP4 error codes at ``times_s``."""
        jd = np.full(times_s.shape, self._jd0)
        fr = self._fr0 + times_s / 86400.0
        whole = np.floor(fr)
        jd = jd + whole
        fr = fr - whole
        err, r_teme_km, v_teme_kms = self._satellite.sgp4_array(jd, fr)
        r_ecef, v_ecef = teme_to_ecef(
            np.asarray(r_teme_km) * 1e3, np.asarray(v_teme_kms) * 1e3, jd, fr
        )
        err = np.asarray(err)
        if np.any(err != 0):
            warnings.warn(
                f"SGP4 failed at {int(np.count_nonzero(err))} of {err.size} time steps "
                "(e.g. decayed orbit); they are reported below the horizon",
                RuntimeWarning,
                stacklevel=3,
            )
            r_ecef[err != 0] = np.nan
            v_ecef[err != 0] = np.nan
        return r_ecef, v_ecef, err

    def compute_pass(
        self,
        t0_s: float,
        t1_s: float,
        dt_s: float,
        f_hz: float = 0.0,
    ) -> tuple[PrecomputedTrajectory, np.ndarray]:
        """Compute satellite pass geometry and Doppler shift.

        Parameters
        ----------
        t0_s : float
            Start time in seconds from epoch.
        t1_s : float
            End time in seconds from epoch (exclusive).
        dt_s : float
            Time step in seconds.
        f_hz : float
            Carrier frequency for Doppler computation. Set to 0 to skip.

        Returns
        -------
        tuple of (PrecomputedTrajectory, numpy.ndarray)
            Trajectory with az/el/range and the Doppler shift in Hz
            (positive while the satellite approaches). Steps where SGP4
            fails have elevation -90 deg, azimuth 0 and range NaN.
        """
        times = np.arange(t0_s, t1_s, dt_s, dtype=float)
        r_ecef, v_ecef, err = self._propagate_ecef(times)
        gs = self._gs
        az, el, rng = look_angles(r_ecef, gs.lat_deg, gs.lon_deg, gs.alt_m)
        az = np.atleast_1d(np.asarray(az, dtype=float))
        el = np.atleast_1d(np.asarray(el, dtype=float))
        rng = np.atleast_1d(np.asarray(rng, dtype=float))

        doppler = np.zeros(times.shape)
        if f_hz > 0:
            station = geodetic_to_ecef(gs.lat_deg, gs.lon_deg, gs.alt_m)
            los = r_ecef - station
            with np.errstate(invalid="ignore", divide="ignore"):
                range_rate = np.einsum("ij,ij->i", los, v_ecef) / rng
            doppler = -f_hz * range_rate / SPEED_OF_LIGHT_MPS

        failed = err != 0
        el[failed] = -90.0
        az[failed] = 0.0
        rng[failed] = np.nan
        doppler[failed] = 0.0

        traj = PrecomputedTrajectory.from_arrays(times, el, az, rng)
        return traj, doppler

    def states_ecef(self, t0_s: float, t1_s: float, dt_s: float) -> list[StateECEF]:
        """Generate satellite Earth-fixed states over a time window.

        Parameters
        ----------
        t0_s : float
            Start time in seconds from epoch.
        t1_s : float
            End time in seconds from epoch (exclusive).
        dt_s : float
            Time step in seconds.

        Returns
        -------
        list of StateECEF
            Earth-fixed states (polar motion neglected). Failed SGP4 steps
            carry NaN position and velocity.
        """
        times = np.arange(t0_s, t1_s, dt_s, dtype=float)
        r_ecef, v_ecef, _ = self._propagate_ecef(times)
        return [
            StateECEF(t_s=float(t), r_m=r_ecef[i].copy(), v_mps=v_ecef[i].copy())
            for i, t in enumerate(times)
        ]
