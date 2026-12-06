"""Config -> builder dispatch for the two EdgeFEM coupling sources."""

from __future__ import annotations

from pathlib import Path

import pytest

from opensatcom.antenna.coupling import CouplingAwareAntenna
from opensatcom.cli.builders import _build_antenna
from opensatcom.io.config_loader import AntennaEndConfig, CouplingConfig

FIXTURES = Path(__file__).parent.parent / "fixtures"
NPZ = FIXTURES / "synthetic_coupling.npz"
PACKAGE_JSON = FIXTURES / "edgefem" / "golden_array_package.json"
PATTERNS_CSV = FIXTURES / "edgefem" / "golden_patterns.csv"


def _end(**coupling_kwargs) -> AntennaEndConfig:
    return AntennaEndConfig(coupling=CouplingConfig(enabled=True, **coupling_kwargs))


class TestSourceDispatch:
    def test_default_source_is_npz(self):
        antenna = _build_antenna(_end(artifact_path=str(NPZ)))
        assert isinstance(antenna, CouplingAwareAntenna)

    def test_edgefem_json_source(self):
        antenna = _build_antenna(
            _end(
                source="edgefem_json",
                artifact_path=str(PACKAGE_JSON),
                patterns_csv_path=str(PATTERNS_CSV),
            )
        )
        assert isinstance(antenna, CouplingAwareAntenna)
        # The golden fixture is the 2x2 contract array
        assert antenna._data.n_elements == 4

    def test_unknown_source_rejected(self):
        # The schema refuses it before any builder runs.
        with pytest.raises(ValueError, match="edgefem_json"):
            _build_antenna(_end(source="hfss", artifact_path=str(NPZ)))

    def test_missing_artifact_path_rejected(self):
        with pytest.raises(ValueError, match="artifact_path is required"):
            _build_antenna(_end())


class TestFromArrayPackage:
    def test_loads_golden_fixture(self):
        antenna = CouplingAwareAntenna.from_array_package(
            PACKAGE_JSON, patterns_csv_path=PATTERNS_CSV
        )
        assert antenna._data.n_elements == 4
        # Gain is finite at broadside — the pattern grid reconstructed
        import numpy as np

        g = antenna.gain_dbi(np.array([0.0]), np.array([0.0]), 10.0e9)
        assert np.isfinite(g[0])

    def test_without_patterns_csv(self):
        antenna = CouplingAwareAntenna.from_array_package(PACKAGE_JSON)
        assert antenna._data.n_elements == 4
