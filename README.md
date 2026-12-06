# OpenSatCom

[![CI](https://github.com/jman4162/opensatcom/actions/workflows/ci.yml/badge.svg)](https://github.com/jman4162/opensatcom/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/opensatcom.svg)](https://pypi.org/project/opensatcom/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![mypy](https://img.shields.io/badge/type--checked-mypy-blue.svg)](https://mypy-lang.org/)

Open-source Python toolkit for satellite communications engineering.

Maps **antenna + RF chain + propagation + mission time-series** to **link margin & capacity**, with reproducible, trade-study-ready outputs.

## Features

- **Snapshot link budgets** — EIRP, G/T, C/N0, Eb/N0, margin in one call
- **Composite propagation** — FSPL + ITU-R P.618-13 rain (P.838-3 coefficients) + P.676-10 Annex 2 gas + P.618 scintillation, combined per P.618 §2.5
- **DVB-S2 modem** — 28 built-in ModCods, analytic BER curves, hysteresis ACM
- **Multi-beam payload** — BeamSet, C/I and C/(N+I) maps with frequency and polarization reuse
- **Mission simulation** — Tier 1 (single-sat), Tier 2 (multi-sat handover), Tier 3 (network traffic, proportional-fair scheduling); visibility kept apart from link outage
- **Trade studies** — DOE (LHS/factorial/random), batch evaluation, Pareto extraction
- **Beautiful visualizations** — Plotly interactive + Seaborn statistical plots
- **HTML reports** — Standalone reports with embedded interactive charts
- **CLI interface** — `opensatcom run`, `mission`, `beammap`, `doe`, `batch`, `pareto`, `sensitivity`, `report`, `mcp serve`

## Installation

```bash
pip install opensatcom
```

For development:
```bash
pip install -e ".[dev]"
```

For Jupyter notebooks:
```bash
pip install -e ".[notebooks]"
```

Optional extras: `pam` (phased-array patterns), `orbit` (SGP4/TLE trajectories),
`sensitivity` (Sobol analysis), `mcp` (MCP server).

See [CHANGELOG.md](CHANGELOG.md) for release notes, including the breaking
changes in 0.8.0.

## Quickstart

```python
from opensatcom.antenna.parametric import ParametricAntenna
from opensatcom.core.models import (
    LinkInputs,
    PropagationConditions,
    RFChainModel,
    Scenario,
    Terminal,
)
from opensatcom.link.engine import DefaultLinkEngine
from opensatcom.link.geometry import terminal_look_angles
from opensatcom.propagation import FreeSpacePropagation

# A GEO satellite on Washington's meridian, seen from Washington, DC.
satellite = Terminal("GEO-Sat", 0.0, -77.0, 35_786_000.0)
ground = Terminal("Ground", 38.9, -77.0, 0.0, system_noise_temp_k=290.0)

link_inputs = LinkInputs(
    tx_terminal=satellite,
    rx_terminal=ground,
    scenario=Scenario(
        name="Ku-DL", direction="downlink",
        freq_hz=12e9, bandwidth_hz=36e6,
        polarization="RHCP", required_metric="ebn0_db", required_value=5.0,
    ),
    tx_antenna=ParametricAntenna(gain_dbi=36.0),
    rx_antenna=ParametricAntenna(gain_dbi=38.0),
    propagation=FreeSpacePropagation(),
    # The ground terminal carries the system noise temperature, so the RF
    # chain's receive temperature stays 0 (a different value warns).
    rf_chain=RFChainModel(tx_power_w=100.0, tx_losses_db=1.5, rx_noise_temp_k=0.0),
)

elev_deg, az_deg, range_m = terminal_look_angles(link_inputs)
print(f"Elevation {elev_deg:.1f} deg, range {range_m / 1e3:.0f} km")  # 45.0 deg, 37407 km

# Geometry comes from the terminal positions (WGS84).
engine = DefaultLinkEngine()
result = engine.evaluate_terminals(link_inputs, PropagationConditions())
print(f"Margin: {result.margin_db:.2f} dB")  # 10.42 dB
```

The geometry comes from the terminal positions; `engine.evaluate_snapshot(elev_deg,
az_deg, range_m, link_inputs, cond)` takes it explicitly. Each antenna receives
angles in its own frame: ground antennas track the satellite and space antennas
point at nadir unless `LinkInputs(tx_pointing=..., rx_pointing=...)` says
otherwise. More in the [quickstart guide](docs/getting-started/quickstart.md).

## Architecture

```
src/opensatcom/
├── core/          # Datamodels, protocols, units, constants
├── antenna/       # PAM wrappers, parametric, cosine, coupling
├── rf/            # RF chain, cascaded stages
├── propagation/   # FSPL, ITU-R rain/gas/scintillation, composite
├── geometry/      # Slant range, elevation/azimuth
├── modem/         # DVB-S2 ModCods, analytic BER, ACM policy
├── link/          # Snapshot link budget engine
├── payload/       # BeamSet, BeamMap, multi-beam interference
├── world/         # WorldSim Tier 1/2/3, traffic, schedulers
├── trades/        # DOE, batch runner, Pareto extraction
├── viz/           # Plotly + Seaborn visualizations
├── reports/       # HTML report generation
├── io/            # Artifact I/O (parquet, yaml, json)
└── cli/           # CLI entry points
```

## CLI Usage

```bash
# Snapshot link evaluation
opensatcom run config.yaml

# Time-series mission simulation
opensatcom mission config.yaml

# Multi-beam capacity map
opensatcom beammap config.yaml

# Design of experiments over the config's trades.parameters (seeded by project.seed)
opensatcom doe config.yaml -n 512 --method lhs

# Batch evaluation: each case overrides the base config
opensatcom batch cases.parquet --config config.yaml --parallel

# Pareto extraction (minimize x, maximize y)
opensatcom pareto results.parquet --x tx_power_w --y margin_db

# Sobol sensitivity (sensitivity extra)
opensatcom sensitivity config.yaml --metric margin_db -n 1024

# Generate report
opensatcom report results.parquet
```

Config files are strict: an unknown or misspelt key is an error (exit status 2)
rather than a silently ignored setting. Besides the sections in
[`examples/example_config.yaml`](examples/example_config.yaml), a config can hold:

- `geometry: {elev_deg, az_deg}` to evaluate `run` at a fixed elevation instead of
  the terminal positions;
- `antenna.<end>.pointing` (`mode: nadir | track | fixed`) and, for PAM arrays,
  `taper` and `steering`;
- `antenna.<end>.coupling` with `pattern_kind: embedded | isolated` for EdgeFEM
  coupling artifacts;
- typed propagation components (`rain` with `rain_rate_mm_per_hr` as R0.01 or a
  `climate_region`, `gas`, `scintillation`);
- `trades.parameters` for `doe` and `sensitivity`;
- `payload.beams[*].channel` and `polarization` for frequency reuse.

The propagation formulas are implemented in the package (no ITU-Rpy dependency),
with these approximations: rain height from latitude per P.839-2 rather than the
P.839-4 maps, R0.01 from the P.837-1 climate regions rather than the P.837-7 maps,
and gaseous attenuation per P.676-10 Annex 2 rather than P.676-13.

## Tutorial Notebooks

| Notebook | Topic | Colab |
|----------|-------|-------|
| `01_quickstart.ipynb` | End-to-end snapshot link budget | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jman4162/opensatcom/blob/main/notebooks/01_quickstart.ipynb) |
| `02_mission_simulation.ipynb` | Time-series mission simulation | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jman4162/opensatcom/blob/main/notebooks/02_mission_simulation.ipynb) |
| `03_multibeam_payload.ipynb` | Multi-series capacity analysis | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jman4162/opensatcom/blob/main/notebooks/03_multibeam_payload.ipynb) |
| `04_propagation_models.ipynb` | Propagation model comparison | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jman4162/opensatcom/blob/main/notebooks/04_propagation_models.ipynb) |
| `05_trade_studies.ipynb` | DOE + Pareto workflow | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jman4162/opensatcom/blob/main/notebooks/05_trade_studies.ipynb) |

## Testing

```bash
pytest tests/ -v              # All tests
pytest tests/ -m golden       # Golden regression tests only
pytest tests/ -m integration  # Integration tests only
ruff check src/ tests/        # Lint
mypy src/opensatcom/          # Type check
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Write tests for new functionality
4. Ensure all tests pass (`pytest tests/`)
5. Submit a pull request

## Measured data

opensatcom consumes simulated EdgeFEM artifacts (npz or ArrayPackage
JSON via `coupling.source`). Measured datasets enter the ecosystem
through the family's [measurement artifact contract](https://github.com/jman4162/agentic-phased-array-builder/blob/main/docs/measurement-contract.md)
(provenance sidecars, scikit-rf or format-complete readers); this repo
deliberately stays dependency-light as the independent cross-check.

## MCP server

Expose the link and trade tools to MCP-compatible agents (install the `mcp` extra):

```bash
pip install "opensatcom[mcp]"
opensatcom mcp serve
```

Client configuration:

```json
{"mcpServers": {"opensatcom": {"command": "opensatcom", "args": ["mcp", "serve"]}}}
```

Six tools: `link_validate_config`, `link_snapshot`, `trade_doe`, `trade_batch`,
`trade_pareto`, `report_render_snapshot`. The surface follows the family convention in
[APAB's mcp-conventions.md](https://github.com/jman4162/agentic-phased-array-builder/blob/main/docs/mcp-conventions.md).

`report_render_snapshot` writes only under `OPENSATCOM_MCP_OUTPUT_DIR` (default: the
server's working directory); paths that resolve outside it are refused.

## Citation

If you use OpenSatCom in your research or publications, please cite:

```bibtex
@software{opensatcom,
  author       = {Hodge, John},
  title        = {OpenSatCom: Open-Source Satellite Communications Engineering Toolkit},
  year         = {2026},
  publisher    = {GitHub},
  url          = {https://github.com/jman4162/opensatcom},
  version      = {0.8.0},
  license      = {MIT}
}
```

## License

MIT License. See [LICENSE](LICENSE) for details.
