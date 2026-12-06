"""OpenSatCom CLI entry point.

Provides the ``opensatcom`` command with subcommands for snapshot evaluation,
mission simulation, beam mapping, DOE, batch processing, Pareto extraction,
sensitivity analysis, and report generation.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

if TYPE_CHECKING:
    from opensatcom.io.config_loader import ProjectConfig
    from opensatcom.world.providers import PrecomputedTrajectory


def _fail(message: str) -> NoReturn:
    """Print an error and exit with the usage status (2)."""
    print(f"Error: {message}", file=sys.stderr)
    sys.exit(2)


def _load_config(path: str | Path) -> ProjectConfig:
    """Load a project config; schema errors exit with status 2."""
    from pydantic import ValidationError

    from opensatcom.io.config_loader import load_config

    try:
        return load_config(path)
    except ValidationError as e:
        _fail(f"invalid config {path}:\n{e}")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser with all subcommands.

    Returns
    -------
    argparse.ArgumentParser
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(
        prog="opensatcom",
        description="Open-source satellite communications engineering toolkit",
    )
    try:
        from importlib.metadata import version as _pkg_version

        _version = _pkg_version("opensatcom")
    except Exception:  # editable/source tree without metadata
        _version = "unknown"
    parser.add_argument("--version", action="version", version=f"%(prog)s {_version}")

    sub = parser.add_subparsers(dest="command")

    # opensatcom mcp serve
    mcp_parser = sub.add_parser("mcp", help="MCP server commands (install the 'mcp' extra)")
    mcp_sub = mcp_parser.add_subparsers(dest="mcp_command")
    mcp_serve = mcp_sub.add_parser("serve", help="Expose the link and trade tools to MCP agents")
    mcp_serve.add_argument(
        "--transport",
        choices=["stdio", "http"],
        default="stdio",
        help="Transport mode",
    )

    # opensatcom run
    run_parser = sub.add_parser("run", help="Snapshot link evaluation")
    run_parser.add_argument("config", help="Path to YAML config file")

    # opensatcom mission
    mission_parser = sub.add_parser("mission", help="Time-series mission simulation")
    mission_parser.add_argument("config", help="Path to YAML config file")

    # opensatcom doe
    doe_parser = sub.add_parser("doe", help="Design of experiments")
    doe_parser.add_argument("config", help="Path to YAML config file")
    doe_parser.add_argument("-n", type=int, default=200, help="Number of cases")
    doe_parser.add_argument("--method", default="lhs", help="Sampling method")

    # opensatcom batch
    batch_parser = sub.add_parser("batch", help="Batch evaluation from parquet")
    batch_parser.add_argument("cases", help="Path to cases parquet file")
    batch_parser.add_argument("--parallel", action="store_true", help="Enable parallel execution")
    batch_parser.add_argument(
        "--config",
        default=None,
        help="Base project config the cases override (default: built-in GEO link)",
    )

    # opensatcom report
    report_parser = sub.add_parser("report", help="Generate report from results")
    report_parser.add_argument("results", help="Path to results parquet file")
    report_parser.add_argument("--format", default="html", choices=["html"])

    # opensatcom pareto
    pareto_parser = sub.add_parser("pareto", help="Pareto extraction from results")
    pareto_parser.add_argument("results", help="Path to results parquet file")
    pareto_parser.add_argument("--x", required=True, help="X-axis metric")
    pareto_parser.add_argument("--y", required=True, help="Y-axis metric")

    # opensatcom beammap
    beammap_parser = sub.add_parser("beammap", help="Multi-beam capacity map evaluation")
    beammap_parser.add_argument("config", help="Path to YAML config file")

    # opensatcom sensitivity
    sens_parser = sub.add_parser("sensitivity", help="Sobol sensitivity analysis")
    sens_parser.add_argument("config", help="Path to YAML config file")
    sens_parser.add_argument("--metric", default="margin_db", help="Output metric to analyze")
    sens_parser.add_argument("-n", type=int, default=1024, help="Base sample count")

    return parser


def cmd_run(args: argparse.Namespace) -> None:
    """Snapshot link evaluation.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments with ``config`` path.
    """
    import pandas as pd

    from opensatcom.cli.builders import build_link_inputs_from_config, snapshot_geometry
    from opensatcom.core.models import PropagationConditions
    from opensatcom.io.workspace import RunContext
    from opensatcom.link.engine import DefaultLinkEngine
    from opensatcom.reports.snapshot import render_snapshot_report

    cfg = _load_config(args.config)
    link_inputs = build_link_inputs_from_config(cfg)

    try:
        elev_deg, az_deg, range_m = snapshot_geometry(cfg, link_inputs)
    except ValueError as e:
        _fail(str(e))

    engine = DefaultLinkEngine()
    out = engine.evaluate_snapshot(
        elev_deg=elev_deg,
        az_deg=az_deg,
        range_m=range_m,
        inputs=link_inputs,
        cond=PropagationConditions(),
    )

    # Save artifacts
    ctx = RunContext(output_dir=cfg.project.output_dir, run_id=cfg.project.name)
    ctx.save_config_snapshot(cfg.model_dump(mode="json"))

    row: dict[str, Any] = {
        "elev_deg": elev_deg,
        "az_deg": az_deg,
        "range_m": range_m,
        "eirp_dbw": out.eirp_dbw,
        "gt_dbk": out.gt_dbk,
        "path_loss_db": out.path_loss_db,
        "cn0_dbhz": out.cn0_dbhz,
        "ebn0_db": out.ebn0_db,
        "margin_db": out.margin_db,
    }
    if out.throughput_mbps is not None:
        row["throughput_mbps"] = out.throughput_mbps
        row["selected_modcod"] = out.selected_modcod
    results_df = pd.DataFrame([row])
    ctx.save_results_parquet(results_df)

    if out.breakdown:
        breakdown_df = pd.DataFrame([out.breakdown])
        ctx.save_breakdown_csv(breakdown_df)
        render_snapshot_report(out.breakdown, cfg.model_dump(), ctx.run_dir / "report.html")

    print(f"Snapshot link budget complete. Margin: {out.margin_db:.2f} dB")
    print(
        f"  Geometry:  elev {elev_deg:.2f} deg, az {az_deg:.2f} deg, range {range_m / 1e3:.1f} km"
    )
    print(f"  EIRP:      {out.eirp_dbw:.2f} dBW")
    print(f"  Path loss:  {out.path_loss_db:.2f} dB")
    print(f"  C/N0:      {out.cn0_dbhz:.2f} dB-Hz")
    print(f"  Eb/N0:     {out.ebn0_db:.2f} dB")
    print(f"  Margin:    {out.margin_db:.2f} dB")
    if out.throughput_mbps is not None:
        print(f"  ModCod:    {out.selected_modcod} ({out.throughput_mbps:.1f} Mbps)")
    print(f"Artifacts saved to: {ctx.run_dir}")


def cmd_mission(args: argparse.Namespace) -> None:
    """Time-series mission simulation.

    Supports both synthetic elevation sweep and SGP4/TLE trajectory
    when ``world.trajectory.type`` is ``"tle"`` in the config.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments with ``config`` path.
    """
    import numpy as np
    import pandas as pd

    from opensatcom.cli.builders import build_link_inputs_from_config
    from opensatcom.core.models import OpsPolicy, PropagationConditions
    from opensatcom.io.config_loader import TleTrajectoryConfig
    from opensatcom.io.workspace import RunContext
    from opensatcom.link.geometry import ground_terminal, space_terminal
    from opensatcom.reports.mission import render_mission_report
    from opensatcom.world.providers import StaticEnvironmentProvider
    from opensatcom.world.sim import SimpleWorldSim

    cfg = _load_config(args.config)
    link_inputs = build_link_inputs_from_config(cfg)

    world_cfg = cfg.world
    if world_cfg is None:
        _fail("'world' section required for mission command")
    if not world_cfg.enabled:
        _fail("world.enabled is false; set it to true to run the mission simulation")

    t0 = world_cfg.t0_s
    t1 = world_cfg.t1_s
    dt = world_cfg.dt_s

    traj_cfg = world_cfg.trajectory
    doppler_arr: np.ndarray | None = None

    if isinstance(traj_cfg, TleTrajectoryConfig):
        try:
            from opensatcom.geometry.sgp4_provider import SGP4TrajectoryProvider

            provider = SGP4TrajectoryProvider(
                traj_cfg.tle_line1, traj_cfg.tle_line2, ground_terminal(link_inputs)
            )
            traj, doppler_arr = provider.compute_pass(t0, t1, dt, f_hz=link_inputs.scenario.freq_hz)
        except ImportError:
            _fail(
                "world.trajectory type 'tle' needs the sgp4 package; "
                "install it with: pip install 'opensatcom[orbit]'"
            )
    else:
        # Synthetic elevation sweep (default)
        traj = _synthetic_trajectory(
            t0, t1, dt, ground_terminal(link_inputs).alt_m, space_terminal(link_inputs).alt_m
        )

    ops = OpsPolicy(
        min_elevation_deg=world_cfg.ops_policy.min_elevation_deg,
        max_scan_deg=world_cfg.ops_policy.max_scan_deg,
    )
    env = StaticEnvironmentProvider(PropagationConditions())

    sim = SimpleWorldSim()
    out = sim.run(link_inputs, traj, ops, env, doppler_hz=doppler_arr)

    # Save artifacts
    ctx = RunContext(output_dir=cfg.project.output_dir, run_id=cfg.project.name)
    ctx.save_config_snapshot(cfg.model_dump(mode="json"))

    results_dict: dict[str, Any] = {
        "time_s": out.times_s,
        "elev_deg": out.elev_deg,
        "range_m": out.range_m,
        "margin_db": out.margin_db,
        "outage": out.outages_mask,
    }
    if out.visible_mask is not None:
        results_dict["visible"] = out.visible_mask
    if out.throughput_mbps is not None:
        results_dict["throughput_mbps"] = out.throughput_mbps
    if out.selected_modcod is not None:
        results_dict["selected_modcod"] = out.selected_modcod
    if out.doppler_hz is not None:
        results_dict["doppler_hz"] = out.doppler_hz
    if out.az_deg is not None:
        results_dict["az_deg"] = out.az_deg

    results_df = pd.DataFrame(results_dict)
    ctx.save_results_parquet(results_df)

    include_plots = cfg.reports.include_plots if cfg.reports is not None else True
    render_mission_report(
        summary=out.summary,
        times_s=out.times_s,
        margin_db=out.margin_db,
        elev_deg=out.elev_deg,
        outages_mask=out.outages_mask,
        config=cfg.model_dump(),
        output_path=ctx.run_dir / "report.html",
        plots_dir=ctx.plots_dir,
        doppler_hz=out.doppler_hz,
        include_plots=include_plots,
    )

    print("Mission simulation complete.")
    for key, val in out.summary.items():
        print(f"  {key}: {val:.4f}")
    if out.doppler_hz is not None:
        valid_doppler = out.doppler_hz[~out.outages_mask]
        if len(valid_doppler) > 0:
            print(f"  doppler_hz_min: {float(np.min(valid_doppler)):.1f}")
            print(f"  doppler_hz_max: {float(np.max(valid_doppler)):.1f}")
    print(f"Artifacts saved to: {ctx.run_dir}")


def _synthetic_trajectory(
    t0: float,
    t1: float,
    dt: float,
    ground_alt_m: float,
    space_alt_m: float,
) -> PrecomputedTrajectory:
    """Generate a synthetic elevation sweep trajectory.

    Parameters
    ----------
    t0 : float
        Start time in seconds.
    t1 : float
        End time in seconds.
    dt : float
        Time step in seconds.
    ground_alt_m : float
        Ground terminal altitude in metres.
    space_alt_m : float
        Space terminal altitude in metres.

    Returns
    -------
    PrecomputedTrajectory
        Trajectory with synthetic elevation sweep.
    """
    import numpy as np

    from opensatcom.geometry.slant import slant_range_m
    from opensatcom.world.providers import PrecomputedTrajectory

    n_steps = int((t1 - t0) / dt)
    times = np.linspace(t0, t1, n_steps)
    elev = np.concatenate(
        [
            np.linspace(5.0, 80.0, n_steps // 2),
            np.linspace(80.0, 5.0, n_steps - n_steps // 2),
        ]
    )
    az = np.zeros(n_steps)
    range_arr = np.array([slant_range_m(ground_alt_m, space_alt_m, e) for e in elev])

    return PrecomputedTrajectory.from_arrays(times, elev, az, range_arr)


def cmd_beammap(args: argparse.Namespace) -> None:
    """Multi-beam capacity map evaluation.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments with ``config`` path.
    """
    from opensatcom.cli.builders import (
        _build_antenna,
        _build_modem,
        _build_terminal,
        build_beam_grid,
        build_beamset_from_config,
    )
    from opensatcom.core.models import PropagationConditions
    from opensatcom.io.workspace import RunContext
    from opensatcom.payload.capacity import compute_beam_map
    from opensatcom.reports.beammap import render_beammap_report

    cfg = _load_config(args.config)

    if cfg.payload is None:
        _fail("'payload' section required for beammap command")
    if cfg.scenario.direction != "downlink":
        _fail(
            "beammap evaluates the forward (downlink) beams at ground points; "
            "set scenario.direction to 'downlink'"
        )

    beamset = build_beamset_from_config(cfg)
    grid_az, grid_el = build_beam_grid(cfg)

    # RX antenna and terminal
    rx_antenna = _build_antenna(cfg.antenna.rx)
    rx_terminal = _build_terminal(cfg.terminals.rx)

    # The payload is the space (tx) terminal of the downlink. Each grid
    # point gets its own ground elevation and slant range.
    space_cfg = cfg.terminals.tx
    modem = _build_modem(cfg.modem) if cfg.modem is not None and cfg.modem.enabled else None

    beam_map = compute_beam_map(
        beamset,
        grid_az,
        grid_el,
        rx_antenna,
        rx_terminal,
        cond=PropagationConditions(),
        beam_selection=cfg.payload.beam_selection,
        sat_alt_m=space_cfg.alt_m,
        modem=modem,
    )

    # Save artifacts
    ctx = RunContext(output_dir=cfg.project.output_dir, run_id=cfg.project.name)
    ctx.save_config_snapshot(cfg.model_dump(mode="json"))
    ctx.save_beammap_parquet(beam_map.to_dataframe())

    render_beammap_report(
        beam_map,
        cfg.model_dump(),
        ctx.run_dir / "report.html",
        plots_dir=ctx.plots_dir,
        include_plots=cfg.reports.include_plots if cfg.reports is not None else True,
    )

    print("Beam map evaluation complete.")
    print(f"  Beams:        {len(beamset)}")
    print(f"  Grid points:  {len(beam_map)}")
    print(f"  Mean SINR:    {beam_map.sinr_db_mean:.2f} dB")
    print(f"  Mean margin:  {beam_map.margin_db_mean:.2f} dB")
    if modem is not None:
        print(f"  Throughput:   {beam_map.throughput_mbps_total:.1f} Mbps")
    print(f"Artifacts saved to: {ctx.run_dir}")


def cmd_report(args: argparse.Namespace) -> None:
    """Generate report from results parquet.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments with ``results`` path and ``format``.
    """
    import pandas as pd

    results_path = Path(args.results)
    if not results_path.exists():
        print(f"Error: results file not found: {results_path}", file=sys.stderr)
        sys.exit(2)

    df = pd.read_parquet(results_path)

    # Detect type based on columns
    if "time_s" in df.columns:
        # Mission results
        import numpy as np

        from opensatcom.reports.mission import render_mission_report

        out_path = results_path.with_suffix(".html")
        summary: dict[str, float]
        if {"visible", "outage"} <= set(df.columns):
            from opensatcom.world.sim import summarize_service

            visible = df["visible"].to_numpy(dtype=bool)
            throughput = (
                df["throughput_mbps"].to_numpy(dtype=float)
                if "throughput_mbps" in df.columns
                else np.zeros(len(df))
            )
            summary = summarize_service(
                df["time_s"].to_numpy(dtype=float),
                visible,
                df["outage"].to_numpy(dtype=bool),
                df["margin_db"].to_numpy(dtype=float),
                throughput,
            )
        else:  # results written before the visibility column existed
            summary = {
                "margin_db_mean": float(df["margin_db"].mean()),
                "margin_db_min": float(df["margin_db"].min()),
            }
        doppler = df["doppler_hz"].to_numpy() if "doppler_hz" in df.columns else None
        render_mission_report(
            summary=summary,
            times_s=df["time_s"].to_numpy(),
            margin_db=df["margin_db"].to_numpy(),
            elev_deg=(df["elev_deg"].to_numpy() if "elev_deg" in df.columns else np.zeros(len(df))),
            outages_mask=(
                df["outage"].to_numpy() if "outage" in df.columns else np.zeros(len(df), dtype=bool)
            ),
            config={},
            output_path=out_path,
            doppler_hz=doppler,
        )
        print(f"Report generated: {out_path}")
    else:
        # Snapshot results
        from opensatcom.reports.snapshot import render_snapshot_report

        out_path = results_path.with_suffix(".html")
        # Numeric columns only: a modem run adds the ModCod name.
        breakdown: dict[str, float] = {
            str(k): float(v)
            for k, v in df.iloc[0].to_dict().items()
            if isinstance(v, int | float) and not isinstance(v, bool)
        }
        render_snapshot_report(breakdown, {}, out_path)
        print(f"Report generated: {out_path}")


def _trade_space(config_path: Path) -> tuple[dict[str, tuple[float, float]], int]:
    """Parameter space and seed from a config's ``trades`` section.

    A file with only a ``trades`` section is accepted (seed 42); any other
    file is validated as a full project config and its ``project.seed`` is
    used.
    """
    import yaml
    from pydantic import ValidationError

    from opensatcom.io.config_loader import TradesSection

    with open(config_path) as f:
        raw = yaml.safe_load(f) or {}

    if set(raw) == {"trades"}:
        try:
            trades = TradesSection.model_validate(raw["trades"])
        except ValidationError as e:
            _fail(f"invalid trades section in {config_path}:\n{e}")
        return dict(trades.parameters), 42

    cfg = _load_config(config_path)
    if cfg.trades is None:
        _fail(f"{config_path} has no trades.parameters section")
    return dict(cfg.trades.parameters), cfg.project.seed


def cmd_doe(args: argparse.Namespace) -> None:
    """Design of experiments — generate parameter cases.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments with ``config`` path, ``n``, and ``method``.
    """
    from opensatcom.trades.doe import DesignOfExperiments

    config_path = Path(args.config)
    space, seed = _trade_space(config_path)

    doe = DesignOfExperiments(space)
    cases_df = doe.generate(n_samples=args.n, method=args.method, seed=seed)

    out_path = config_path.parent / "cases.parquet"
    cases_df.to_parquet(out_path, index=False)
    print(
        f"DOE: generated {len(cases_df)} cases ({args.method}, seed {seed}) "
        f"with {len(space)} parameters"
    )
    print(f"Saved to: {out_path}")


def cmd_batch(args: argparse.Namespace) -> None:
    """Batch evaluation from parquet cases.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments with ``cases`` path, ``parallel`` flag and an
        optional base ``config``.
    """
    import pandas as pd

    from opensatcom.trades.batch import BatchRunner

    cases_path = Path(args.cases)
    if not cases_path.exists():
        print(f"Error: cases file not found: {cases_path}", file=sys.stderr)
        sys.exit(2)

    cases_df = pd.read_parquet(cases_path)
    config_path = getattr(args, "config", None)
    base_config = None
    if config_path is not None:
        # Validate the base once so schema errors are reported up front.
        base_config = _load_config(config_path).model_dump(exclude_unset=True)
    try:
        results_df = BatchRunner().run(cases_df, base_config=base_config, parallel=args.parallel)
    except ValueError as e:
        _fail(str(e))

    out_path = cases_path.parent / "results.parquet"
    results_df.to_parquet(out_path, index=False)
    print(f"Batch: evaluated {len(results_df)} cases")
    print(f"Saved to: {out_path}")


def cmd_pareto(args: argparse.Namespace) -> None:
    """Pareto extraction from results.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments with ``results`` path, ``x``, and ``y`` columns.
    """
    import pandas as pd

    from opensatcom.trades.pareto import extract_pareto_front, plot_pareto

    results_path = Path(args.results)
    if not results_path.exists():
        print(f"Error: results file not found: {results_path}", file=sys.stderr)
        sys.exit(2)

    df = pd.read_parquet(results_path)
    x_col = getattr(args, "x")
    y_col = getattr(args, "y")

    pareto_df = extract_pareto_front(df, x_col, y_col)

    pareto_path = results_path.parent / "pareto.parquet"
    pareto_df.to_parquet(pareto_path, index=False)

    fig = plot_pareto(df, x_col, y_col, pareto_df)
    plot_path = results_path.parent / "pareto.png"
    fig.savefig(plot_path, dpi=150)

    print(f"Pareto: {len(pareto_df)} optimal points from {len(df)} total")
    print(f"Saved to: {pareto_path}, {plot_path}")


def cmd_sensitivity(args: argparse.Namespace) -> None:
    """Sobol sensitivity analysis.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments with ``config`` path, ``metric``, and ``n``.
    """
    import numpy as np

    from opensatcom.trades.batch import BatchRunner
    from opensatcom.trades.sensitivity import compute_sobol_indices, generate_sobol_samples
    from opensatcom.viz.trades import plot_sensitivity_bar

    config_path = Path(args.config)
    cfg = _load_config(config_path)
    if cfg.trades is None:
        _fail(f"{config_path} has no trades.parameters section")
    param_space = dict(cfg.trades.parameters)

    n = args.n
    metric = args.metric

    print(
        f"Generating Sobol samples (n={n}, params={len(param_space)}, seed={cfg.project.seed})..."
    )
    try:
        cases_df = generate_sobol_samples(param_space, n, seed=cfg.project.seed)
    except ValueError as e:
        _fail(str(e))
    print(f"  Total samples: {len(cases_df)}")

    try:
        results_df = BatchRunner().run(cases_df, base_config=cfg.model_dump(exclude_unset=True))
    except ValueError as e:
        _fail(str(e))

    if metric not in results_df.columns:
        _fail(f"metric '{metric}' not found in results. Available: {list(results_df.columns)}")

    results_arr = results_df[metric].to_numpy().astype(np.float64)
    n_bad = int(np.sum(~np.isfinite(results_arr)))
    if n_bad:
        _fail(
            f"{n_bad} of {len(results_arr)} samples gave a non-finite {metric}; "
            f"Sobol indices would be meaningless. Narrow the parameter bounds."
        )

    sobol = compute_sobol_indices(param_space, results_arr, n)

    print(f"\nSobol indices for '{metric}':")
    print(f"  {'Parameter':<25} {'S1':>8} {'ST':>8}")
    print(f"  {'-' * 25} {'-' * 8} {'-' * 8}")
    for i, name in enumerate(sobol.param_names):
        print(f"  {name:<25} {sobol.S1[i]:>8.4f} {sobol.ST[i]:>8.4f}")

    # Generate plot
    fig = plot_sensitivity_bar(
        sobol.param_names,
        sobol.S1,
        sobol.ST,
        sobol.S1_conf,
        sobol.ST_conf,
        metric_name=metric,
    )
    plot_path = config_path.parent / "sensitivity.html"
    fig.write_html(str(plot_path))
    print(f"\nSensitivity plot saved to: {plot_path}")


def cmd_mcp(args: argparse.Namespace) -> None:
    """Start the MCP server (mcp serve).

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments with ``mcp_command`` and ``transport``.
    """
    if getattr(args, "mcp_command", None) != "serve":
        print("usage: opensatcom mcp serve [--transport {stdio,http}]", file=sys.stderr)
        sys.exit(2)

    from opensatcom.mcp.server import run_server

    transport = args.transport
    if transport == "http":
        # The SDK's name for the HTTP transport; users should not have to know it.
        transport = "streamable-http"
    # stderr, never stdout: on the stdio transport, stdout carries the
    # JSON-RPC stream and a banner there corrupts it.
    print(f"[opensatcom mcp serve] Starting MCP server (transport={transport})", file=sys.stderr)
    run_server(transport=transport)


def main() -> None:
    """CLI entry point — parse arguments and dispatch to subcommand handler."""
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    dispatch = {
        "mcp": cmd_mcp,
        "run": cmd_run,
        "mission": cmd_mission,
        "beammap": cmd_beammap,
        "report": cmd_report,
        "doe": cmd_doe,
        "batch": cmd_batch,
        "pareto": cmd_pareto,
        "sensitivity": cmd_sensitivity,
    }

    handler = dispatch.get(args.command)
    if handler is None:
        print(f"opensatcom {args.command}: not yet implemented")
        sys.exit(1)

    try:
        handler(args)
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(2)
    except Exception as e:
        print(f"Runtime error: {e}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(3)
