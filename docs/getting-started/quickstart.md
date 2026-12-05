# Quickstart

## 1. First Link Budget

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

`engine.evaluate_snapshot(elev_deg, az_deg, range_m, link_inputs, cond)` takes
the geometry explicitly instead. Each antenna receives angles in its own frame:
ground antennas track the satellite and space antennas point at nadir by default;
pass `tx_pointing`/`rx_pointing` (an `AntennaPointing`) to `LinkInputs` to
change that.

## 2. Mission Simulation

```bash
opensatcom mission examples/example_config.yaml
```

Or via Python, with a `PrecomputedTrajectory` (elevation, azimuth and range per
step) and a `StaticEnvironmentProvider`:

```python
from opensatcom.core.models import OpsPolicy
from opensatcom.world.sim import SimpleWorldSim

sim = SimpleWorldSim()
result = sim.run(link_inputs, trajectory, OpsPolicy(min_elevation_deg=10.0), env)
s = result.summary
print(f"Visible {s['visibility']:.0%} of the pass")
print(f"Link closes on {s['link_availability']:.0%} of the visible time")
```

A step is visible when the satellite is above the elevation mask and each
antenna sees the other terminal within `max_scan_deg` of its boresight. The
summary keeps visibility and link outage apart: `availability` (service over all
steps) is `visibility × link_availability`, and `outage_seconds` splits into
`not_visible_seconds` and `link_outage_seconds`. Margin statistics cover the
visible steps.

## 3. Multi-Beam Payload

```python
from opensatcom.payload.beam import Beam
from opensatcom.payload.beamset import BeamSet
from opensatcom.payload.capacity import compute_beam_map

beamset = BeamSet(beams, scenario, propagation, rf_chain)
beam_map = compute_beam_map(
    beamset, grid_az, grid_el, rx_antenna, rx_terminal,
    cond=cond, sat_alt_m=35_786_000.0,
)
print(f"Mean C/(N+I): {beam_map.cnir_db_mean:.2f} dB")
print(f"Mean margin: {beam_map.margin_db_mean:.2f} dB")
```

With `sat_alt_m`, each grid point gets its own elevation and slant range. Margins
count co-channel interference: give each `Beam` a `channel` and a
`polarization` to model frequency reuse.

## 4. Trade Studies

```python
from opensatcom.trades import (
    BatchRunner,
    DesignOfExperiments,
    RequirementsTemplate,
    extract_pareto_front,
)

req = RequirementsTemplate()
req.add("freq_hz", 10e9, 30e9)
req.add("tx_power_w", 10.0, 200.0)

cases = DesignOfExperiments(req.to_parameter_space()).generate(200, method="lhs", seed=42)

# The built-in base is a GEO link at 30 deg elevation; pass base_config_path=
# (or base_config= to run()) to vary your own link.
results = BatchRunner().run(cases)

# Least transmit power for the most margin.
pareto = extract_pareto_front(results, "tx_power_w", "margin_db")
```

Case columns are aliases (`freq_hz`, `tx_power_w`, `elev_deg`, ...) or dotted
config paths such as `propagation.components.1.rain_rate_mm_per_hr`; an unknown
name is an error.

## 5. Visualizations

```python
from opensatcom.viz import plot_link_margin_timeline

fig = plot_link_margin_timeline(result.times_s, result.margin_db, result.outages_mask)
fig.show()
```

## CLI Commands

| Command | Description |
|---------|-------------|
| `opensatcom run config.yaml` | Snapshot link evaluation |
| `opensatcom mission config.yaml` | Time-series mission simulation |
| `opensatcom beammap config.yaml` | Multi-beam capacity map |
| `opensatcom doe config.yaml -n 500` | Design of experiments |
| `opensatcom batch cases.parquet --config config.yaml` | Batch evaluation |
| `opensatcom pareto results.parquet --x tx_power_w --y margin_db` | Pareto extraction |
| `opensatcom sensitivity config.yaml -n 1024` | Sobol sensitivity analysis |
| `opensatcom report results.parquet` | Generate HTML report |

See the full [CLI Reference](../cli.md) for detailed usage.
