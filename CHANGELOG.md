# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/) (pre-1.0: minor versions may break).

## [0.8.0] - Unreleased

This release corrects physics and wiring defects found in an adversarial
review. Many results change; the breaking changes come first.

### Breaking changes

- **Antenna angles are in each antenna's own frame.** Antennas used to receive
  the ground terminal's (elevation, azimuth) as if it were their own (theta, phi),
  so a satellite pattern was read at the user's elevation. Ground antennas now
  track by default (theta = 0) and space antennas point at nadir (theta = the
  off-nadir angle). A satellite PAM array therefore shows its nadir scan loss;
  pass `tx_pointing=AntennaPointing("track")` to `LinkInputs` (or
  `pointing: {mode: track}` in the config) for the old numbers.
- **Mission visibility applies `max_scan_deg`.** `OpsPolicy.max_scan_deg`
  (default 60) was declared but never applied. A nadir-pointing satellite now
  loses the terminal beyond 60 degrees off nadir.
- **Mission summary.** `availability` keeps its meaning (fraction of all steps
  with service); new keys `visibility`, `link_availability`,
  `not_visible_seconds` and `link_outage_seconds` separate coverage from link
  outage. Margin statistics now cover every visible step, negative margins
  included, instead of only the steps that closed.
- **Propagation values change.** Rain follows ITU-R P.618-13 with P.838-3
  coefficients (elevation and polarization tilt), P.839-2 rain height and
  P.837-1 R0.01; `rain_rate_mm_per_hr` is R0.01, the 0.01 % rain rate. Gas
  follows P.676-10 Annex 2, scintillation P.618-13 §2.4.1, and the composite
  combines rain and scintillation as sqrt(A_rain² + A_scint²) (P.618 §2.5).
- **DVB-S2 ACM decides on Es/N0** against the ETSI EN 302 307-1 Table 13
  thresholds (they were compared with Eb/N0). `ModemModel.evaluate` takes C/N0,
  bandwidth and `t_s`; the engine makes one modem call per snapshot.
- **Beam-map margins include interference.** Eb/N0, margin and throughput come
  from C/(N0+I0). `compute_beam_map` gains `sat_alt_m` (per-point elevation and
  range) and keyword-only `modem` and `model`; beams carry `channel` and
  `polarization`.
- **Coupling.** `CouplingAwareAntenna` no longer applies (I + S)^-1 to embedded
  element patterns, which already contain the coupling. `pattern_kind:
  embedded` (default) superposes them as given; `isolated` applies the active
  mismatch 1 - |S w|² / |w|².
- **Strict configs.** Every config section forbids unknown keys. Removed keys
  that did nothing: `antenna.*.pam.impairments`, `coupling.metadata_path`,
  `modem.curves`, `world.trajectories` and the unused handover settings in
  `world.ops_policy`. `rf_chain.stages` together with non-zero
  `tx_losses_db`/`rx_noise_temp_k`, `model: pam` without a `pam` section, and
  a section for the model not selected are errors. Combinations that used to
  fail mid-run are schema errors too (exit status 2): no receive system
  temperature (terminal, `rf_chain.rx_noise_temp_k` or `stages`),
  `throughput_mbps` without an enabled modem or with `required_value <= 0`,
  `nadir` pointing on the ground end or `fixed` on the space end, and
  `coupling.freq_hz` with the `.npz` source.
- **`opensatcom beammap` requires `scenario.direction: downlink`.** The
  interference model evaluates forward beams at ground points; on an uplink it
  used the satellite as the victim terminal.
- **Proportional-fair scheduler** solves weighted proportional fairness with
  demand caps (water-filling, work-conserving); the old split was proportional
  to demand. Negative priorities raise.
- **Tier-3 capacity** without a modem is the Shannon capacity B log2(1 + C/N);
  with a modem it is the modem rate.
- **`link_snapshot` (MCP)** uses the config geometry when `elev_deg` is not
  given; `report_render_snapshot` writes only under `OPENSATCOM_MCP_OUTPUT_DIR`
  (default: the working directory).
- **`opensatcom report --format pdf`** is no longer accepted (it wrote HTML).
- `generate_saltelli_samples` is deprecated in favour of `generate_sobol_samples`;
  it rounds an `n` that is not a power of two up, with a warning.

### Fixed

- SGP4 states are rotated from TEME to Earth-fixed (GMST, IAU-82) and stations
  use WGS84; a GEO satellite no longer sweeps 98 degrees of elevation per day, and
  Doppler uses the Earth-fixed velocity.
- Uplinks pass the ground altitude first to `slant_range_m`, which rejects a
  satellite that is not above the terminal (a zero-length path gave margins of
  hundreds of dB); TLE missions use the ground terminal as the station.
- `required_metric: throughput_mbps` yields 10 log10(throughput / required) and
  needs a modem; `Scenario` validates direction, polarization and metric names.
- The ACM hold time no longer freezes reused modems at their first ModCod; the
  world simulations pass `t_s` and reset the ACM per run; `selected_modcod`
  reaches the mission outputs.
- Mission throughput keeps the modem rate on steps below the requirement.
- `opensatcom run` takes the geometry from the terminals (or a `geometry`
  section) instead of a fixed 30 degrees and refuses a satellite below the
  horizon.
- `opensatcom mission` refuses `world.enabled: false` and fails when a TLE
  trajectory needs the missing `sgp4` instead of using the synthetic pass;
  `reports.include_plots` is honoured.
- `opensatcom doe` and `sensitivity` use `project.seed`; `sensitivity` evaluates
  the config instead of a built-in link, uses SALib's Sobol sampler, and stops on
  non-finite results instead of replacing them with 0.
- `BatchRunner` writes each case through aliases or dotted config paths (list
  indices allowed), rejects unknown names (MCP's `rf_chain.tx_power_w` did
  nothing), and honours `base_config_path`; `opensatcom batch` takes `--config`.
- Config keys that were parsed but ignored now reach their models: parametric
  `scan_loss_model`, PAM `taper` and `steering`, per-end `pointing`,
  `scenario.data_rate_bps`, typed rain/gas/scintillation parameters, the ACM
  policy, `world.enabled`, `reports.include_plots`, `project.seed`.
- `ParametricAntenna` implements `scan_loss_model: cosine`; `PamArrayAntenna`
  applies the projected-aperture loss in both beam modes.
- Coupling patterns are interpolated linearly with phi folded into the grid
  (cut-style grids under half a turn of phi are closed at phi0 + 180 from the
  mirrored first cut), the array factor uses the requested frequency and
  element z, and `active_reflection`/`mismatch_loss_db` expose the active
  reflection.
- `rf_chain.tx_losses_db` reduces every beam's EIRP; duplicate beam ids are
  rejected; points beyond the limb are skipped with a warning.
- `config_snapshot.yaml` records every value the run used, defaults included,
  and loads back with `load_config`.
- Reports escape user strings, label units from the key suffix and show the
  installed version; `opensatcom report` on mission results shows the
  visibility summary.
- A terminal `system_noise_temp_k` that differs from a non-zero
  `rf_chain.rx_noise_temp_k` warns (the terminal value wins, as before).
- `polarization_loss_db` raises on unknown polarizations.
- The version has one source (`opensatcom.__version__`, which read 0.6.0
  while `pyproject.toml` said 0.7.0); `pyproject.toml` reads it, and
  `CITATION.cff` and the citation snippets agree.
- The README, docs and notebooks use consistent geometry (the quickstart
  evaluated a GEO satellite at 0°E at a hard-coded 30° from Washington, DC,
  where it sits at 1.4°), real result columns in the Pareto examples, and
  payload-grid offsets that fall on the Earth in the multi-beam notebook.

### Added

- `opensatcom.interop.run_link`, registered as the `opensatcom-link` engine in
  the `sysml2kit.engines` entry-point group: one snapshot link budget from a
  ProjectConfig-shaped payload plus a `snapshot` section (`elev_deg`, and
  optionally `az_deg`, `range_m`, `rain_rate_mm_per_hr` as R0.01,
  `availability_target`). It returns flat scalar metrics with `margin_db`
  renamed `link_margin_db` (the phased-array-systems key), the geometry used
  and the itemized breakdown merged in. A `geometry` section supplies the
  elevation and azimuth defaults. Unknown snapshot keys, out-of-range values,
  and a rain rate or availability target with no propagation component to use
  it, are errors.
- `opensatcom.geometry.frames` (WGS84, ENU, GMST, TEME to ECEF) and
  `opensatcom.link.geometry` (look angles from terminal positions, per-antenna
  angles); `AntennaPointing`; `DefaultLinkEngine.evaluate_terminals`.
- `PropagationConditions.station_lat_deg`, `station_alt_m` and
  `polarization_tilt_deg`, filled from the ground terminal by the link engine
  and the beam-map interference model (`link.engine.station_conditions`).
- `WorldSimOutputs.visible_mask`; `opensatcom.world.sim.link_visible` and
  `summarize_service`; the mission parquet records `visible`,
  `throughput_mbps` and `selected_modcod`.
- Config sections `geometry` and `trades`; the cross-polar isolation and
  per-beam channels for frequency reuse.
- Property tests for rain fade versus availability, throughput versus C/N and
  ACM convergence.
- CI installs the `orbit` and `sensitivity` extras so their tests run, and
  type-checks with the `mcp` extra.

### Known limitations

- The ITU-R models are implemented in the package rather than through ITU-Rpy:
  rain height from latitude (P.839-2, not the P.839-4 maps), R0.01 from the
  P.837-1 climate regions (not the P.837-7 maps), and P.676-10 Annex 2 rather
  than P.676-13.
- P.618-13 step 10 is applied as written. Where the 0.01 % fade exceeds about
  90 dB (low elevation near the equator, Ka band and above), its exponent turns
  negative below p = 0.01 %, so a stricter target gives a slightly smaller fade.
- The Tier-3 network simulation evaluates one shared geometry for all users.

## Earlier releases

Changes up to 0.7.0 are recorded in the git history.
