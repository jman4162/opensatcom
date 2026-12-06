# CLI Reference

OpenSatCom provides a command-line interface for all major workflows. All commands are invoked via `opensatcom <command>`.

```bash
opensatcom --version      # Print version
opensatcom --help         # Show available commands
```

---

## `opensatcom run`

Evaluate a snapshot link budget from a YAML config file.

```bash
opensatcom run config.yaml
```

**Arguments:**

| Argument | Description |
|----------|-------------|
| `config` | Path to YAML config file |

The geometry comes from the terminal positions (WGS84 look angles from the
ground terminal to the space terminal); a `geometry:` section with `elev_deg`
and `az_deg` overrides it, with the slant range computed from the terminal
altitudes. A space terminal below the ground terminal's horizon is an error.

**Outputs:** `config_snapshot.yaml`, `results.parquet` (with `elev_deg`,
`az_deg`, `range_m`, and `throughput_mbps`/`selected_modcod` when a modem is
enabled), `report.html`, `link_breakdown.csv`.

**Example output** (`examples/example_config.yaml`):

```
Snapshot link budget complete. Margin: 17.24 dB
  Geometry:  elev 30.14 deg, az 179.80 deg, range 989.4 km
  EIRP:      47.88 dBW
  Path loss:  178.24 dB
  C/N0:      106.25 dB-Hz
  Eb/N0:     23.24 dB
  Margin:    17.24 dB
Artifacts saved to: runs/run_<timestamp>_leo_user_terminal
```

### Config files

Every section rejects unknown keys, so a misspelt setting is an error rather than
silently ignored, and enumerations (direction, polarization, required metric,
antenna model, pointing mode, climate region, ...) are checked. A config that
fails validation exits with status 2 and names the offending field.

---

## `opensatcom mission`

Run a time-series mission simulation (Tier 1 single-sat pass).

```bash
opensatcom mission config.yaml
```

**Arguments:**

| Argument | Description |
|----------|-------------|
| `config` | Path to YAML config file (must include an enabled `world` section) |

A `world.trajectory` of `type: tle` needs the `orbit` extra (`sgp4`); without it
the command fails instead of falling back to the synthetic pass. A step is
visible when the satellite is above `ops_policy.min_elevation_deg` and each
antenna sees the other terminal within `ops_policy.max_scan_deg` of its
boresight; the summary reports `visibility`, `link_availability` (visible steps
with non-negative margin) and `availability` (their product), and splits
`outage_seconds` into `not_visible_seconds` and `link_outage_seconds`.

**Outputs:** `config_snapshot.yaml`, `results.parquet` (time series with
`visible`, `outage`, and `throughput_mbps`/`selected_modcod` with a modem),
`report.html` (plots unless `reports.include_plots: false`).

---

## `opensatcom beammap`

Evaluate a multi-beam capacity map across an angular grid.

```bash
opensatcom beammap config.yaml
```

**Arguments:**

| Argument | Description |
|----------|-------------|
| `config` | Path to YAML config file (must include `payload` section and `scenario.direction: downlink`) |

Each grid point gets its own elevation and slant range from the space
terminal's altitude. Margins and throughput use C/(N0+I0): only beams on the
same `channel` interfere, and cross-polar beams are reduced by the polarization
isolation.

**Outputs:** `config_snapshot.yaml`, `beammap.parquet`, `report.html` with SINR heatmaps.

---

## `opensatcom doe`

Generate design-of-experiments parameter cases for trade studies.

```bash
opensatcom doe config.yaml -n 500 --method lhs
```

**Arguments:**

| Argument | Description |
|----------|-------------|
| `config` | Path to YAML config file (must include `trades.parameters` section) |
| `-n` | Number of cases to generate (default: 200) |
| `--method` | Sampling method: `lhs`, `random`, or `factorial` (default: `lhs`) |

`trades.parameters` maps each parameter to `[low, high]`. Names are aliases
(`freq_hz`, `bandwidth_hz`, `data_rate_bps`, `required_value`, `tx_power_w`,
`tx_losses_db`, `rx_noise_temp_k`, `tx_gain_dbi`, `rx_gain_dbi`, `elev_deg`,
`az_deg`) or dotted config paths (`propagation.components.1.rain_rate_mm_per_hr`);
unknown names are an error. Sampling uses `project.seed`.

```yaml
trades:
  parameters:
    tx_power_w: [10.0, 400.0]
    freq_hz: [12.0e9, 30.0e9]
```

**Outputs:** `cases.parquet` (next to the config) with one row per parameter combination.

---

## `opensatcom batch`

Batch-evaluate parameter cases from a parquet file.

```bash
opensatcom batch cases.parquet --config config.yaml --parallel
```

**Arguments:**

| Argument | Description |
|----------|-------------|
| `cases` | Path to cases parquet file (from `doe` command) |
| `--config` | Base project config the cases override (default: a built-in GEO link at 30 deg elevation) |
| `--parallel` | Enable parallel execution using multiprocessing |

Each column of the cases file is written into the base config before the case
is evaluated; a column that names no parameter is an error.

**Outputs:** `results.parquet` with the case parameters and `elev_deg`,
`az_deg`, `range_m`, `eirp_dbw`, `gt_dbk`, `path_loss_db`, `cn0_dbhz`,
`ebn0_db`, `margin_db` (plus `throughput_mbps` and `selected_modcod` with a
modem).

---

## `opensatcom pareto`

Extract the Pareto-optimal front from batch results.

```bash
opensatcom pareto results.parquet --x tx_power_w --y margin_db
```

The front minimizes the `--x` column and maximizes the `--y` column.

**Arguments:**

| Argument | Description |
|----------|-------------|
| `results` | Path to results parquet file (from `batch` command) |
| `--x` | X-axis metric column name (required) |
| `--y` | Y-axis metric column name (required) |

**Outputs:** `pareto.parquet` (optimal points) and `pareto.png` (scatter plot).

---

## `opensatcom report`

Generate an HTML report from existing results.

```bash
opensatcom report results.parquet --format html
```

**Arguments:**

| Argument | Description |
|----------|-------------|
| `results` | Path to results parquet file |
| `--format` | Output format: `html` (the only one) |

Auto-detects result type (snapshot vs. mission) based on columns present; for
mission results with a `visible` column the report shows the visibility and
link-availability summary.

---

## `opensatcom sensitivity`

Sobol sensitivity of one output metric to the `trades.parameters` ranges (needs
the `sensitivity` extra, SALib).

```bash
opensatcom sensitivity config.yaml --metric margin_db -n 1024
```

| Argument | Description |
|----------|-------------|
| `config` | Path to YAML config file with a `trades.parameters` section |
| `--metric` | Output metric to analyze (default: `margin_db`) |
| `-n` | Base sample count, a power of two (default: 1024) |

Every sample is evaluated against the config, sampled with `project.seed`. A
non-finite metric stops the run with an error.

---

## `opensatcom mcp serve`

Expose the link and trade tools to MCP-compatible agents (needs the `mcp` extra).

```bash
opensatcom mcp serve [--transport stdio|http]
```

`report_render_snapshot` writes only under the directory named by
`OPENSATCOM_MCP_OUTPUT_DIR` (default: the server's working directory); a path
that resolves outside it, symlinks included, is refused.

---

## Typical Workflow

```bash
# 1. Quick snapshot evaluation
opensatcom run my_link.yaml

# 2. Full mission simulation
opensatcom mission my_link.yaml

# 3. Trade study pipeline
opensatcom doe my_link.yaml -n 512 --method lhs
opensatcom batch cases.parquet --config my_link.yaml --parallel
opensatcom pareto results.parquet --x tx_power_w --y margin_db
opensatcom sensitivity my_link.yaml --metric margin_db -n 1024
opensatcom report results.parquet
```
