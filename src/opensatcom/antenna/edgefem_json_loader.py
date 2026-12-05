"""Loader for EdgeFEM's ArrayPackage JSON artifact (the format EdgeFEM ships).

EdgeFEM exports finite-array results as ``EdgeFEM_ArrayPackage`` JSON v1.0
(S-matrices, positions, frequencies) plus a companion CSV of embedded element
patterns as two principal-plane cuts per port. This loader turns that pair
into :class:`~opensatcom.antenna.edgefem_loader.CouplingData`.

Contract terms, pinned by the vendored golden fixture from EdgeFEM's
``edgefem.contract`` module (refresh with ``scripts/refresh_edgefem_fixture.py``):

- ``format`` / ``version`` are the handshake; unknown values are an error.
- S-matrix entries are ``[re, im]`` pairs; scattering parameters at the stated
  reference impedance. :class:`CouplingAwareAntenna` uses them for the active
  reflection coefficients and the port mismatch; the embedded patterns
  already contain the coupling. (EdgeFEM's contract text suggests an
  ``(I + S)^-1`` correction; that is a decoupling network, not a coupling
  model, and is not applied.)
- Positions are metres, 3-vectors; the loader keeps all three columns.
- Pattern CSV: ``port_index, theta_deg, phi0_mag, phi0_phase_deg, phi90_mag,
  phi90_phase_deg``; theta from the array normal in degrees; magnitudes are
  linear voltage patterns relative to isotropic (|p|^2 is element gain).

Two-cut approximation: the CSV carries only the phi = 0 (E-plane) and
phi = 90 deg (H-plane) cuts, so the full pattern grid is reconstructed with a
separable expansion ``p(theta, phi) = E(theta) cos^2(phi) + H(theta)
sin^2(phi)``. That is an approximation, adequate for coupling-aware link
bookkeeping and stated here so nobody mistakes it for full-grid data.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from opensatcom.antenna.edgefem_loader import CouplingData

_EXPECTED_FORMAT = "EdgeFEM_ArrayPackage"
_SUPPORTED_VERSIONS = {"1.0"}

_CSV_COLUMNS = [
    "port_index",
    "theta_deg",
    "phi0_mag",
    "phi0_phase_deg",
    "phi90_mag",
    "phi90_phase_deg",
]


def load_array_package(
    json_path: str | Path,
    patterns_csv_path: str | Path | None = None,
    freq_hz: float | None = None,
    phi_step_deg: float = 15.0,
) -> CouplingData:
    """Load an EdgeFEM ArrayPackage JSON (+ optional patterns CSV).

    Parameters
    ----------
    json_path : str | Path
        Path to the ``EdgeFEM_ArrayPackage`` JSON file.
    patterns_csv_path : str | Path | None
        Companion embedded-pattern CSV. When omitted, isotropic unit patterns
        are used and a note lands in the metadata.
    freq_hz : float | None
        Frequency to slice the S-matrix list at (nearest match). Defaults to
        the first frequency in the artifact.
    phi_step_deg : float
        Azimuthal grid step for the reconstructed pattern grid.

    Returns
    -------
    CouplingData
        With ``theta_grid_deg`` the polar cut angle from the array normal and
        ``phi_grid_deg`` the azimuthal angle of the reconstructed grid.
    """
    doc = json.loads(Path(json_path).read_text())

    fmt = doc.get("format")
    version = doc.get("version")
    if fmt != _EXPECTED_FORMAT:
        raise ValueError(f"not an EdgeFEM ArrayPackage: format={fmt!r}")
    if version not in _SUPPORTED_VERSIONS:
        raise ValueError(
            f"unsupported ArrayPackage version {version!r}; "
            f"supported: {sorted(_SUPPORTED_VERSIONS)}"
        )

    frequencies = np.asarray(doc["frequencies"], dtype=float)
    n_elem = int(doc["num_elements"])

    positions = np.asarray(doc["element_positions"], dtype=float)
    if positions.shape != (n_elem, 3):
        raise ValueError(f"element_positions shape {positions.shape} != ({n_elem}, 3)")

    freq_index = 0
    if freq_hz is not None:
        freq_index = int(np.argmin(np.abs(frequencies - float(freq_hz))))
    selected_freq = float(frequencies[freq_index])

    entry = doc["S_matrices"][freq_index]
    if float(entry["frequency"]) != selected_freq:
        raise ValueError(
            f"S_matrices[{freq_index}] frequency {entry['frequency']} does not match "
            f"frequencies[{freq_index}] = {selected_freq}"
        )
    raw = np.asarray(entry["data"], dtype=float)
    if raw.shape != (n_elem, n_elem, 2):
        raise ValueError(f"S-matrix data shape {raw.shape} != ({n_elem}, {n_elem}, 2)")
    coupling = raw[..., 0] + 1j * raw[..., 1]

    metadata: dict = {
        "format": fmt,
        "version": version,
        "model_name": doc.get("model_name", ""),
        "reference_impedance_ohm": float(doc.get("reference_impedance", 50.0)),
        "source_json": str(json_path),
        "selected_freq_hz": selected_freq,
    }

    if patterns_csv_path is None:
        theta_grid = np.linspace(-90.0, 90.0, 37)
        phi_grid = np.arange(0.0, 360.0 + phi_step_deg / 2, phi_step_deg)
        patterns = np.ones((n_elem, theta_grid.size, phi_grid.size), dtype=complex)
        metadata["patterns"] = "isotropic (no CSV provided)"
    else:
        theta_grid, cuts = _read_pattern_cuts(patterns_csv_path, n_elem)
        phi_grid = np.arange(0.0, 360.0 + phi_step_deg / 2, phi_step_deg)
        phi_rad = np.radians(phi_grid)
        cos2 = np.cos(phi_rad) ** 2
        sin2 = np.sin(phi_rad) ** 2
        patterns = np.empty((n_elem, theta_grid.size, phi_grid.size), dtype=complex)
        for port in range(n_elem):
            e_cut, h_cut = cuts[port]
            patterns[port] = np.outer(e_cut, cos2) + np.outer(h_cut, sin2)
        metadata["patterns"] = "two-cut separable reconstruction"
        metadata["source_patterns_csv"] = str(patterns_csv_path)

    return CouplingData(
        coupling_matrix=coupling,
        element_patterns=patterns,
        theta_grid_deg=theta_grid,
        phi_grid_deg=phi_grid,
        freq_hz=selected_freq,
        array_positions_m=positions,
        metadata=metadata,
    )


def _read_pattern_cuts(
    csv_path: str | Path, n_elem: int
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Read the per-port E-plane and H-plane cuts as complex voltage patterns."""
    rows: dict[int, list[tuple[float, complex, complex]]] = {}
    with open(csv_path, newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != _CSV_COLUMNS:
            raise ValueError(f"pattern CSV columns {reader.fieldnames} != {_CSV_COLUMNS}")
        for record in reader:
            port = int(record["port_index"])
            theta = float(record["theta_deg"])
            e_field = float(record["phi0_mag"]) * np.exp(
                1j * np.radians(float(record["phi0_phase_deg"]))
            )
            h_field = float(record["phi90_mag"]) * np.exp(
                1j * np.radians(float(record["phi90_phase_deg"]))
            )
            rows.setdefault(port, []).append((theta, e_field, h_field))

    if sorted(rows) != list(range(n_elem)):
        raise ValueError(f"pattern CSV ports {sorted(rows)} != 0..{n_elem - 1}")

    theta_ref: np.ndarray | None = None
    cuts: list[tuple[np.ndarray, np.ndarray]] = []
    for port in range(n_elem):
        samples = sorted(rows[port])
        theta_arr = np.asarray([s[0] for s in samples], dtype=float)
        if theta_ref is None:
            theta_ref = theta_arr
            if not np.all(np.diff(theta_arr) > 0):
                raise ValueError("theta grid must be strictly increasing")
        elif not np.array_equal(theta_arr, theta_ref):
            raise ValueError(f"port {port} theta grid differs from port 0")
        cuts.append(
            (
                np.asarray([s[1] for s in samples]),
                np.asarray([s[2] for s in samples]),
            )
        )
    assert theta_ref is not None
    return theta_ref, cuts
