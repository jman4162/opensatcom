"""Coupling-aware antenna model using EdgeFEM artifacts."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from opensatcom.antenna.edgefem_loader import CouplingData, load_npz_artifact
from opensatcom.core.constants import SPEED_OF_LIGHT_MPS
from opensatcom.core.units import w_to_dbw

PATTERN_KINDS = ("embedded", "isolated")


class CouplingAwareAntenna:
    """Phased-array antenna built from EdgeFEM element patterns and S-matrix.

    The array is excited with uniform-amplitude steering weights ``w``
    (incident waves at the element ports). Two kinds of element pattern
    are supported:

    ``pattern_kind="embedded"`` (default; what EdgeFEM exports)
        Each pattern was computed with its own port driven and every other
        port terminated in a matched load, so it already contains the
        mutual coupling. The far field is the superposition
        ``E = sum_n w_n c_n g_n e^{jk r_n . r}``, with no coupling matrix
        applied, and the realized gain is ``|E|^2 / sum |w_n|^2``. The
        patterns are gain patterns (EdgeFEM: ``|mag|^2`` is element gain,
        referred to the power the port accepts), so ``c_n = sqrt(1 -
        |S_nn|^2)`` refers them to the incident power. Scan-dependent
        active mismatch then follows from the superposition itself.

    ``pattern_kind="isolated"``
        Patterns of an element alone. The isolated-array realized gain is
        multiplied by the active mismatch efficiency ``1 - |S w|^2 /
        |w|^2``: the power reflected back to the sources when every port
        sees its active reflection coefficient. This keeps the isolated
        pattern shape (it does not model pattern distortion from coupling)
        and conserves power.

    Earlier versions applied ``(I + S)^-1`` to the element responses. That
    is a decoupling (compensation) network, not a coupling model; applied
    to embedded patterns it counted coupling a second time.

    Angle convention: ``theta`` is the polar angle from the array normal
    (the pattern grid's first axis) and ``phi`` the azimuth about it (the
    grid's second axis), in degrees. Direction cosines are ``u = sin(theta)
    cos(phi)``, ``v = sin(theta) sin(phi)``, ``w = cos(theta)``. Element
    patterns are taken as referenced to each element's own position.

    Pattern grids are interpolated linearly. A grid with theta >= 0 should
    cover a full turn of phi (it is closed periodically). A cut-style grid,
    whose negative theta range mirrors the positive one, needs less:
    ``(theta, phi + 180)`` is read as ``(-theta, phi)``, and a grid under
    half a turn of phi (such as E/H cuts at 0 and 90 deg) is closed at
    ``phi0 + 180`` from the mirrored first cut, which needs theta samples
    symmetric about 0. Other signed-theta grids are closed periodically
    like theta >= 0 grids.

    Frequency: the S-matrix, patterns and steering phases belong to the
    artifact's frequency; :meth:`gain_dbi` evaluates the array factor at the
    requested frequency (phase-shifter beam squint) and warns once when
    that is more than 1 % away from the artifact's frequency.

    Parameters
    ----------
    coupling_data : CouplingData
        Coupling data loaded from an EdgeFEM artifact.
    steering_az_deg : float
        Steering phi (azimuthal angle around the array normal), degrees.
        The parameter name is historical; it maps to phi above.
    steering_el_deg : float
        Steering theta (polar angle from the array normal), degrees.
        The parameter name is historical; it maps to theta above.
    pattern_kind : {"embedded", "isolated"}
        What the element patterns are (see above).

    Raises
    ------
    ValueError
        For an unknown ``pattern_kind`` or inconsistent array shapes.
    """

    def __init__(
        self,
        coupling_data: CouplingData,
        steering_az_deg: float = 0.0,
        steering_el_deg: float = 0.0,
        pattern_kind: str = "embedded",
    ) -> None:
        if pattern_kind not in PATTERN_KINDS:
            raise ValueError(
                f"unknown pattern_kind {pattern_kind!r}; expected one of {PATTERN_KINDS}"
            )
        self._data = coupling_data
        self._steering_az = steering_az_deg
        self._steering_el = steering_el_deg
        self.pattern_kind = pattern_kind

        n = coupling_data.n_elements
        s = np.asarray(coupling_data.coupling_matrix, dtype=complex)
        if s.shape != (n, n):
            raise ValueError(f"coupling_matrix shape {s.shape} is not square")
        patterns = np.asarray(coupling_data.element_patterns, dtype=complex)
        if patterns.shape[0] != n:
            raise ValueError(f"element_patterns has {patterns.shape[0]} elements, S has {n}")

        freq = np.atleast_1d(np.asarray(coupling_data.freq_hz, dtype=float))
        if freq.size > 1:
            warnings.warn(
                f"CouplingData lists {freq.size} frequencies but one S-matrix; "
                f"using {freq[0]:g} Hz",
                UserWarning,
                stacklevel=2,
            )
        self._freq_hz = float(freq[0])
        self._freq_warned = False

        positions = np.asarray(coupling_data.array_positions_m, dtype=float)
        self._xyz = np.zeros((n, 3))
        self._xyz[:, : positions.shape[1]] = positions[:, :3]

        # Steering weights: phase settings computed at the artifact frequency.
        self._weights = self._compute_steering_weights()
        w_power = float(np.sum(np.abs(self._weights) ** 2))
        reflected = s @ self._weights
        self._active_reflection: np.ndarray = reflected / self._weights
        self._mismatch_eff = max(0.0, 1.0 - float(np.sum(np.abs(reflected) ** 2)) / w_power)

        if pattern_kind == "embedded":
            port_eff = np.maximum(0.0, 1.0 - np.abs(np.diag(s)) ** 2)
            self._excitation = self._weights * np.sqrt(port_eff)
            self._power_scale = 1.0 / w_power
        else:
            self._excitation = self._weights.copy()
            self._power_scale = self._mismatch_eff / w_power

        theta_grid = np.asarray(coupling_data.theta_grid_deg, dtype=float)
        phi_grid = np.asarray(coupling_data.phi_grid_deg, dtype=float)
        self._phi0 = float(phi_grid[0])
        # Cut-style grids (signed theta whose negative range mirrors the
        # positive one, under a full turn of phi) describe the other
        # half-plane through (theta, phi) = (-theta, phi - 180). Other grids,
        # including a full turn with a little negative theta, wrap in phi.
        self._half_plane = bool(
            theta_grid[0] < 0.0
            and theta_grid[0] <= -theta_grid[-1] + 1e-9
            and phi_grid[-1] - phi_grid[0] < 360.0 - 1e-9
        )
        # Highest phi read directly; queries above it are folded. A cut grid
        # under half a turn is closed at phi0 + 180 by the interpolator.
        self._phi_last = float(phi_grid[-1])
        if self._half_plane:
            self._phi_last = max(self._phi_last, self._phi0 + 180.0)
        self._interp = self._build_interpolator(theta_grid, phi_grid, patterns, self._half_plane)

    @staticmethod
    def _build_interpolator(
        theta_grid: np.ndarray, phi_grid: np.ndarray, patterns: np.ndarray, half_plane: bool
    ) -> RegularGridInterpolator:
        """One linear interpolator over all elements, periodic in phi."""
        values = np.moveaxis(patterns, 0, -1)  # (N_theta, N_phi, N_elem)
        span = phi_grid[-1] - phi_grid[0]
        if span > 360.0 + 1e-9:
            raise ValueError(f"phi grid spans {span:g} deg, more than one turn")
        if not half_plane and not np.isclose(span, 360.0):
            # Close the period: queries are folded into [phi0, phi0 + 360).
            phi_grid = np.concatenate([phi_grid, [phi_grid[0] + 360.0]])
            values = np.concatenate([values, values[:, :1]], axis=1)
        elif half_plane and span < 180.0 - 1e-9:
            # Close the half turn: (theta, phi0 + 180) is (-theta, phi0), so
            # phi between the last cut and phi0 + 180 interpolates toward the
            # mirrored first cut instead of falling outside the grid.
            if not np.allclose(theta_grid, -theta_grid[::-1]):
                raise ValueError(
                    f"a signed-theta (cut) grid spanning {span:g} deg of phi needs a theta "
                    f"grid symmetric about 0 to close the half turn"
                )
            phi_grid = np.concatenate([phi_grid, [phi_grid[0] + 180.0]])
            values = np.concatenate([values, values[::-1, :1]], axis=1)
        return RegularGridInterpolator(
            (theta_grid, phi_grid), values, method="linear", bounds_error=False, fill_value=0.0
        )

    @property
    def active_reflection(self) -> np.ndarray:
        """Active reflection coefficient at each port, ``(S w)_n / w_n``."""
        return np.array(self._active_reflection, copy=True)

    @property
    def mismatch_loss_db(self) -> float:
        """Array active mismatch loss, ``-10 log10(1 - |S w|^2 / |w|^2)``, in dB."""
        return -10.0 * math.log10(max(self._mismatch_eff, 1e-20))

    def _compute_steering_weights(self) -> np.ndarray:
        """Uniform steering weights toward (theta, phi) = (steering_el, steering_az)."""
        k = 2.0 * np.pi * self._freq_hz / SPEED_OF_LIGHT_MPS
        theta0 = np.radians(self._steering_el)
        phi0 = np.radians(self._steering_az)
        r0 = np.array(
            [np.sin(theta0) * np.cos(phi0), np.sin(theta0) * np.sin(phi0), np.cos(theta0)]
        )
        weights: np.ndarray = np.exp(-1j * k * (self._xyz @ r0)) / np.sqrt(self._data.n_elements)
        return weights

    def _evaluate_array_gain(
        self, theta_deg: np.ndarray, phi_deg: np.ndarray, f_hz: float | None = None
    ) -> np.ndarray:
        """Linear realized gain toward the given directions (vectorized)."""
        theta = np.atleast_1d(np.asarray(theta_deg, dtype=float))
        phi = np.broadcast_to(np.asarray(phi_deg, dtype=float), theta.shape)
        f = self._freq_hz if f_hz is None else float(f_hz)

        phi0 = self._phi0
        th_q = theta.ravel().copy()
        ph_q = phi0 + np.mod(phi.ravel() - phi0, 360.0)
        if self._half_plane:
            other = ph_q > self._phi_last + 1e-9
            th_q[other] = -th_q[other]
            ph_q[other] -= 180.0
        response = self._interp(np.column_stack([th_q, ph_q]))  # (M, N_elem)

        k = 2.0 * np.pi * f / SPEED_OF_LIGHT_MPS
        th = np.radians(th_q)
        ph = np.radians(ph_q)
        r_hat = np.column_stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
        array_factor = np.exp(1j * k * (r_hat @ self._xyz.T))  # (M, N_elem)
        field = (response * array_factor) @ self._excitation
        gain = np.abs(field) ** 2 * self._power_scale
        return np.asarray(gain.reshape(theta.shape))

    def gain_dbi(self, theta_deg: np.ndarray, phi_deg: np.ndarray, f_hz: float) -> np.ndarray:
        """Realized gain in dBi toward antenna-frame directions.

        Parameters
        ----------
        theta_deg : numpy.ndarray
            Polar angles from the array normal in degrees.
        phi_deg : numpy.ndarray
            Azimuthal angles in degrees.
        f_hz : float
            Carrier frequency in Hz (array-factor phase; see class notes).

        Returns
        -------
        numpy.ndarray
            Gain values in dBi, same shape as *theta_deg*.
        """
        if not self._freq_warned and abs(f_hz - self._freq_hz) > 0.01 * self._freq_hz:
            self._freq_warned = True
            warnings.warn(
                f"Coupling data are for {self._freq_hz:g} Hz; evaluating at {f_hz:g} Hz "
                "uses them unchanged (only the array-factor phase follows the frequency)",
                UserWarning,
                stacklevel=2,
            )
        gain_lin = self._evaluate_array_gain(theta_deg, phi_deg, f_hz)
        return np.asarray(10.0 * np.log10(np.maximum(gain_lin, 1e-20)))

    def eirp_dbw(self, theta_deg: float, phi_deg: float, f_hz: float, tx_power_w: float) -> float:
        """Compute EIRP in a given direction.

        Parameters
        ----------
        theta_deg : float
            Polar angle from the array normal in degrees.
        phi_deg : float
            Azimuth about the normal in degrees.
        f_hz : float
            Carrier frequency in Hz.
        tx_power_w : float
            Transmit power in watts.

        Returns
        -------
        float
            EIRP in dBW.
        """
        g = self.gain_dbi(np.array([theta_deg]), np.array([phi_deg]), f_hz)
        return w_to_dbw(tx_power_w) + float(g[0])

    @classmethod
    def from_npz(
        cls,
        artifact_path: str | Path,
        steering_az_deg: float = 0.0,
        steering_el_deg: float = 0.0,
        pattern_kind: str = "embedded",
    ) -> CouplingAwareAntenna:
        """Load coupling data from .npz and construct antenna.

        Parameters
        ----------
        artifact_path : str or Path
            Path to the ``.npz`` file containing EdgeFEM coupling data.
        steering_az_deg : float
            Beam steering azimuth in degrees (default 0.0).
        steering_el_deg : float
            Beam steering elevation in degrees (default 0.0).
        pattern_kind : {"embedded", "isolated"}
            What the stored element patterns are.

        Returns
        -------
        CouplingAwareAntenna
            Constructed antenna with loaded coupling data.
        """
        data = load_npz_artifact(artifact_path)
        return cls(data, steering_az_deg, steering_el_deg, pattern_kind=pattern_kind)

    @classmethod
    def from_array_package(
        cls,
        json_path: str | Path,
        patterns_csv_path: str | Path | None = None,
        steering_az_deg: float = 0.0,
        steering_el_deg: float = 0.0,
        freq_hz: float | None = None,
        pattern_kind: str = "embedded",
    ) -> CouplingAwareAntenna:
        """Load an EdgeFEM ``ArrayPackage`` JSON and construct the antenna.

        Parameters
        ----------
        json_path : str or Path
            ``EdgeFEM_ArrayPackage`` JSON (S-matrices, positions).
        patterns_csv_path : str or Path, optional
            Companion embedded-patterns CSV; without it, element patterns
            fall back to the loader's default.
        steering_az_deg, steering_el_deg : float
            Beam steering angles in degrees.
        freq_hz : float, optional
            Frequency to slice the S-matrices at (nearest match); defaults
            to the loader's choice.
        pattern_kind : {"embedded", "isolated"}
            What the patterns are; EdgeFEM exports embedded patterns.
        """
        from opensatcom.antenna.edgefem_json_loader import load_array_package

        data = load_array_package(
            json_path,
            patterns_csv_path=patterns_csv_path,
            freq_hz=freq_hz,
        )
        return cls(data, steering_az_deg, steering_el_deg, pattern_kind=pattern_kind)
