"""EdgeFEM artifact loading — coupling matrices and element patterns."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class CouplingData:
    """Parsed coupling and element pattern data from EdgeFEM artifacts.

    Attributes
    ----------
    coupling_matrix : complex scattering matrix, shape (N_elem, N_elem).
        Consumers apply the (I + S)^-1 coupling correction; see
        CouplingAwareAntenna.
    element_patterns : linear complex voltage patterns relative to isotropic,
        shape (N_elem, N_theta, N_phi); |p|^2 is element gain.
    theta_grid_deg : polar angle from the array normal, degrees, shape
        (N_theta,), strictly increasing.
    phi_grid_deg : azimuthal angle around the normal, degrees, shape
        (N_phi,), strictly increasing.
    freq_hz : frequency (scalar or array of frequencies)
    array_positions_m : element positions, shape (N_elem, 2) or (N_elem, 3)
    metadata : additional metadata from the artifact
    """

    coupling_matrix: np.ndarray
    element_patterns: np.ndarray
    theta_grid_deg: np.ndarray
    phi_grid_deg: np.ndarray
    freq_hz: float | np.ndarray
    array_positions_m: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_elements(self) -> int:
        return int(self.coupling_matrix.shape[0])


def load_npz_artifact(path: str | Path) -> CouplingData:
    """Load coupling data from the six-key ``.npz`` layout.

    This is opensatcom's own historical layout, kept for backward
    compatibility with existing fixtures. EdgeFEM has never produced it: what
    EdgeFEM actually ships is the ``EdgeFEM_ArrayPackage`` JSON plus a
    two-cut pattern CSV, loaded by
    :func:`opensatcom.antenna.edgefem_json_loader.load_array_package`.

    Expected arrays in the .npz:
    - coupling_matrix: (N_elem, N_elem) complex
    - element_patterns: (N_elem, N_theta, N_phi) complex
    - theta_grid_deg: (N_theta,)
    - phi_grid_deg: (N_phi,)
    - freq_hz: scalar or (N_freq,)
    - array_positions_m: (N_elem, 2) or (N_elem, 3)

    Optional:
    - metadata_keys, metadata_values: parallel arrays for metadata
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"EdgeFEM artifact not found: {path}")

    data = np.load(path, allow_pickle=True)

    required = [
        "coupling_matrix",
        "element_patterns",
        "theta_grid_deg",
        "phi_grid_deg",
        "freq_hz",
        "array_positions_m",
    ]
    for key in required:
        if key not in data:
            raise ValueError(f"Missing required array '{key}' in {path}")

    freq = data["freq_hz"]
    freq_val: float | np.ndarray = float(freq) if freq.ndim == 0 else freq

    metadata: dict[str, Any] = {}
    if "metadata_keys" in data and "metadata_values" in data:
        keys = data["metadata_keys"]
        vals = data["metadata_values"]
        for k, v in zip(keys, vals):
            metadata[str(k)] = v

    return CouplingData(
        coupling_matrix=data["coupling_matrix"],
        element_patterns=data["element_patterns"],
        theta_grid_deg=data["theta_grid_deg"],
        phi_grid_deg=data["phi_grid_deg"],
        freq_hz=freq_val,
        array_positions_m=data["array_positions_m"],
        metadata=metadata,
    )
