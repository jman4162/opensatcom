# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

OpenSatCom is an open-source Python toolkit for satellite communications engineering. It maps **antenna + RF chain + propagation + mission time-series → link margin & capacity**, with reproducible, trade-study-ready outputs.

OpenSatCom is a **domain + glue layer**: it does not reimplement array, FEM or system engines. The exception is the ITU-R propagation recommendations (P.618-13, P.838-3, P.676-10 Annex 2, P.839-2, P.837-1), implemented in `propagation/` rather than through ITU-Rpy; P.839-4/P.837-7 maps and P.676-13 are not used (see CHANGELOG known limitations). It integrates with:
- **PAM** (phased-array-modeling): optional phased-array pattern synthesis (analytic fallback when not installed)
- **EdgeFEM**: artifact ingestion from `.npz` coupling data (no runtime dependency on edgefem)
- **PAS** (phased-array-systems): planned integration (not yet implemented)
- **APAB** (agentic-phased-array-builder): planned integration (not yet implemented)

## Build & Development Commands

```bash
# Install in development mode
pip install -e ".[dev]"

# Run all tests
pytest tests/

# Run a single test
pytest tests/test_file.py::test_name -v

# Type checking
mypy src/opensatcom/

# Linting
ruff check src/ tests/

# CLI entry points
opensatcom run config.yaml          # snapshot link evaluation
opensatcom mission config.yaml      # time-series mission simulation
opensatcom beammap config.yaml      # multi-beam capacity map
opensatcom doe config.yaml -n 500 --method lhs   # design of experiments
opensatcom batch cases.parquet --config config.yaml --parallel
opensatcom report results.parquet
opensatcom pareto results.parquet --x tx_power_w --y margin_db   # minimize x, maximize y
opensatcom sensitivity config.yaml --metric margin_db -n 1024     # n a power of two
opensatcom mcp serve                # MCP tools; reports confined to $OPENSATCOM_MCP_OUTPUT_DIR
```

CI (`.github/workflows/ci.yml`) runs `ruff check src/ tests/`, `mypy src/opensatcom/` (with the `mcp` extra) and `pytest tests/` with the `pam,mcp,orbit,sensitivity` extras. Version: `src/opensatcom/__init__.py` is the single source (hatch reads it); `tests/unit/test_version.py` checks CITATION.cff, the README/docs bibtex and CHANGELOG.md agree.

## Architecture (Module Layout)

```
src/opensatcom/
├── core/          # Datamodels (Terminal, Scenario, etc.), units, constants, serialization
├── antenna/       # PAM wrappers + EdgeFEM ingestion adapters
├── rf/            # RF chain models (tx power, losses, noise temp cascades)
├── propagation/   # FSPL, ITU-R P.618 rain, P.676 gas, scintillation, composite
├── geometry/      # Slant range, elevation/azimuth, pointing, Doppler shift, SGP4/TLE trajectory
├── modem/         # DVB-S2 ModCod table, analytic BER curves, ACM hysteresis policy
├── link/          # Snapshot link budget engine, margin computation, throughput, polarization loss
├── payload/       # BeamSet, BeamMap, multi-beam interference
├── world/         # WorldSim Tier 1/2/3, traffic models, schedulers, handover
├── trades/        # DOE (LHS/factorial/random), batch runner, Pareto extraction, Sobol sensitivity
├── viz/           # Plotly interactive + Seaborn statistical visualizations
├── reports/       # HTML report generation with optional Plotly embeds
├── io/            # Artifact I/O (parquet, json, yaml, hdf5)
└── cli/           # CLI entrypoints (run, mission, beammap, doe, batch, pareto)
```

## Key Design Patterns

**Protocol-based interfaces** — Public seams use `typing.Protocol` + frozen dataclasses. Key protocols: `AntennaModel`, `PropagationModel`, `PerformanceCurve`, `ACMPolicy`, `LinkEngine`, `TrajectoryProvider`, `EnvironmentProvider`.

**Plugin architecture** — Propagation models registered via builders. FSPL, ITU-R rain (P.618), gas (P.676), and scintillation are built-in. Config types: `"fspl"`, `"itur_rain"/"rain"`, `"itur_gas"/"gas"`, `"scintillation"`.

**Composite propagation** — `CompositePropagation` combines loss components per P.618 §2.5: FSPL and gas add in dB, rain and scintillation combine as sqrt(A_rain² + A_scint²). Noise/interference sum in linear domain then convert to dB. `rain_rate_mm_per_hr` is R0.01.

**Antenna frames and pointing** — every `AntennaModel.gain_dbi` takes angles in the antenna's own frame (theta off boresight, phi about it). `link/geometry.py` converts the ground terminal's look angles per end using `AntennaPointing`: ground antennas track by default, space antennas point at nadir (theta = off-nadir angle). `DefaultLinkEngine.evaluate_terminals` derives the geometry from WGS84 terminal positions.

**Visibility vs outage** — a mission step is visible when elevation ≥ `OpsPolicy.min_elevation_deg` and each antenna's off-boresight angle ≤ `max_scan_deg` (`world.sim.link_visible`); `summarize_service` reports `visibility`, `link_availability`, `availability` (their product) and splits outage seconds. Keep these apart in new simulations.

**Tiered world model** — Tier 1: single satellite ↔ terminal. Tier 2: multi-sat handover. Tier 3: network traffic with weighted proportional-fair (water-filling with demand caps) / round-robin scheduling; capacity is the modem rate or Shannon B log2(1 + C/N).

**DVB-S2 modem** — 28 built-in ModCods with analytic BER curves anchored at the ETSI EN 302 307-1 Table 13 Es/N0 thresholds; the ACM decides on Es/N0. `get_dvbs2_modcod_table()` and `get_dvbs2_performance_curves()` provide defaults. Config-driven via `modem.enabled: true`.

**Trade studies** — `RequirementsTemplate` → `DesignOfExperiments` (LHS via scipy) → `BatchRunner` → `extract_pareto_front`. All wired via CLI. Case columns are aliases (`io.config_loader.PARAMETER_ALIASES`) or dotted config paths with list indices (`propagation.components.1.rain_rate_mm_per_hr`); unknown names raise.

**Visualizations** — `viz/` module with Plotly interactive (timeline, heatmaps, trades, constellation) and Seaborn statistical (distributions, waterfalls, availability heatmaps).

**Run artifacts** — Every run directory (`runs/run_<timestamp>_<name>/`) holds `config_snapshot.yaml`, `results.parquet`, `report.html` and `plots/` (snapshot runs add `link_breakdown.csv`). Deterministic outputs for given configs.

## Dependencies

Core: `numpy`, `pandas`, `pyyaml`, `pydantic`, `matplotlib`, `pyarrow`, `scipy`, `plotly`, `seaborn`

Optional: `sgp4` (orbit extra — TLE trajectory), `SALib` (sensitivity extra — Sobol analysis)

## Unit & Coordinate Conventions

- Internal representation: **SI units** (Hz, meters, seconds, Kelvin, Watts)
- dB-space fields are explicitly named: `eirp_dbw`, `cn0_dbhz`, `gt_dbk`, `margin_db`
- Helper utilities: `lin_to_db10`, `db10_to_lin`, `lin_to_db20`, `db20_to_lin`, `w_to_dbw`, `dbw_to_w`
- Coordinates: local tangent plane (ENU) at terminal; satellite direction in az/el relative to terminal; stations on WGS84 (`geometry/frames.py`)
- SGP4 states are TEME; `geometry/frames.teme_to_ecef` rotates them to Earth-fixed before any look angle or Doppler

## Configuration

Project config is YAML-driven with sections: `project`, `scenario`, `terminals`, `geometry`, `antenna`, `rf_chain`, `propagation`, `modem`, `world`, `trades`, `reports`, `payload`. The schema (`io/config_loader.py`, Pydantic v2) is strict: every section forbids unknown keys and enumerations are Literals. A new config key must reach a model (wire it in `cli/builders.py` and test it), never be parsed and ignored. CLI schema errors exit with status 2.

## Testing Strategy

- **Golden test vectors** in `tests/golden/`: each value is worked by hand or traced to a reference (ITU-R, ETSI, Vallado) in its docstring; aggregate pins say they are regression values. Re-derive before changing one.
- **Property tests** in `tests/unit/test_properties.py`: rain fade vs availability, throughput vs C/N0, ACM convergence.
- **Unit tests** in `tests/unit/`: all modules
- **Integration tests** in `tests/integration/`: CLI commands
- Test markers: `integration`, `golden`

## Roadmap

- **P0 (v0.1)** ✅: Snapshot link engine, FSPL, ModCod/ACM, WorldSim Tier 1, HTML reports
- **P1 (v0.2)** ✅: Multi-beam payload, interference model, capacity maps
- **P2 (v0.3)** ✅: EdgeFEM coupling, multi-sat handover, cascaded RF chain
- **P3 (v0.4)** ✅: ITU-R propagation, DVB-S2, trades module, network traffic Tier 3, CI/CD, Plotly/Seaborn viz, Jupyter tutorials
- **P4 (v0.5)** ✅: Polarization mismatch loss, itemized link budget breakdown, SGP4/TLE trajectory provider, Doppler shift, Sobol sensitivity analysis

## Git & GitHub

- All commits must be authored by **John Hodge (jman4162)**: `git config user.name "John Hodge"`, `git config user.email "jah70@vt.edu"`
- The active `gh` account must be **jman4162** before pushing. Switch with: `gh auth switch --user jman4162`
