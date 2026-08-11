"""Tests for the MCP layer (registry, tool behavior, path safety)."""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("mcp", reason="mcp extra not installed")

from opensatcom.mcp import tools_link, tools_report, tools_trade  # noqa: E402
from opensatcom.mcp.server import get_mcp  # noqa: E402

EXPECTED_TOOLS = {
    "link_validate_config",
    "link_snapshot",
    "trade_doe",
    "trade_batch",
    "trade_pareto",
    "report_render_snapshot",
}

HELLO_WORLD_CONFIG: dict = {
    "project": {"name": "mcp-test", "output_dir": "runs"},
    "scenario": {
        "name": "dl",
        "direction": "downlink",
        "freq_hz": 19.7e9,
        "bandwidth_hz": 200e6,
        "polarization": "RHCP",
        "required_metric": "ebn0_db",
        "required_value": 6.0,
    },
    "terminals": {
        "tx": {"name": "sat", "lat_deg": 0.0, "lon_deg": 0.0, "alt_m": 550e3},
        "rx": {
            "name": "ut",
            "lat_deg": 47.6,
            "lon_deg": -122.3,
            "alt_m": 50.0,
            "system_noise_temp_k": 500.0,
        },
    },
    "antenna": {
        "tx": {"model": "parametric", "parametric": {"gain_dbi": 30.0}},
        "rx": {"model": "parametric", "parametric": {"gain_dbi": 35.0}},
    },
    "rf_chain": {"tx_power_w": 200.0, "tx_losses_db": 2.0, "rx_noise_temp_k": 500.0},
    "propagation": {"model": "composite", "components": [{"type": "fspl"}]},
}


def test_all_tools_registered():
    registered = {tool.name for tool in asyncio.run(get_mcp().list_tools())}
    assert registered >= EXPECTED_TOOLS, f"Missing: {EXPECTED_TOOLS - registered}"


def test_singleton():
    assert get_mcp() is get_mcp()


def test_server_name():
    assert get_mcp().name == "opensatcom"


def test_validate_config_ok():
    result = asyncio.run(tools_link.link_validate_config(HELLO_WORLD_CONFIG))
    assert result["status"] == "completed"
    assert result["ok"] is True


def test_validate_config_reports_errors():
    bad = dict(HELLO_WORLD_CONFIG)
    bad["scenario"] = {"name": "dl"}  # missing required fields
    result = asyncio.run(tools_link.link_validate_config(bad))
    assert result["status"] == "completed"
    assert result["ok"] is False
    assert result["errors"], "expected at least one schema error"
    assert all("loc" in e and "msg" in e for e in result["errors"])


def test_link_snapshot_matches_engine_path():
    """The MCP tool must agree with the direct engine path exactly."""
    from opensatcom.cli.builders import build_link_inputs_from_config
    from opensatcom.core.models import PropagationConditions
    from opensatcom.geometry.slant import slant_range_m
    from opensatcom.io.config_loader import ProjectConfig
    from opensatcom.link.engine import DefaultLinkEngine

    result = asyncio.run(tools_link.link_snapshot(HELLO_WORLD_CONFIG, elev_deg=30.0))
    assert result["status"] == "completed"

    cfg = ProjectConfig.model_validate(HELLO_WORLD_CONFIG)
    inputs = build_link_inputs_from_config(cfg)
    range_m = slant_range_m(inputs.rx_terminal.alt_m, inputs.tx_terminal.alt_m, 30.0)
    direct = DefaultLinkEngine().evaluate_snapshot(
        elev_deg=30.0, az_deg=0.0, range_m=range_m, inputs=inputs, cond=PropagationConditions()
    )
    assert result["margin_db"] == pytest.approx(direct.margin_db, abs=1e-9)
    assert result["eirp_dbw"] == pytest.approx(direct.eirp_dbw, abs=1e-9)


def test_trade_doe_deterministic():
    space = {"rf_chain.tx_power_w": [50.0, 400.0]}
    a = asyncio.run(tools_trade.trade_doe(space, n_samples=8, seed=7))
    b = asyncio.run(tools_trade.trade_doe(space, n_samples=8, seed=7))
    assert a["status"] == b["status"] == "completed"
    assert a["cases"] == b["cases"]
    assert a["n_cases"] == 8


def test_trade_batch_and_pareto_round_trip():
    doe = asyncio.run(
        tools_trade.trade_doe({"rf_chain.tx_power_w": [50.0, 400.0]}, n_samples=6, seed=3)
    )
    batch = asyncio.run(tools_trade.trade_batch(doe["cases"], HELLO_WORLD_CONFIG))
    assert batch["status"] == "completed"
    assert batch["n_cases"] == 6
    assert all("margin_db" in row for row in batch["results"])

    front = asyncio.run(
        tools_trade.trade_pareto(
            batch["results"],
            x="rf_chain.tx_power_w",
            y="margin_db",
            minimize_x=True,
            minimize_y=False,
        )
    )
    assert front["status"] == "completed"
    assert 1 <= front["n_front"] <= 6


def test_report_render_snapshot(tmp_path):
    snap = asyncio.run(tools_link.link_snapshot(HELLO_WORLD_CONFIG))
    assert snap["status"] == "completed" and snap["breakdown"]
    out = tmp_path / "report.html"
    result = asyncio.run(
        tools_report.report_render_snapshot(snap["breakdown"], HELLO_WORLD_CONFIG, str(out))
    )
    assert result["status"] == "saved"
    assert out.exists() and out.stat().st_size > 0


def test_errors_returned_not_raised():
    result = asyncio.run(tools_link.link_snapshot({"not": "a config"}))
    assert result["status"] == "failed"
    assert "error" in result


def test_path_traversal_rejected(tmp_path):
    result = asyncio.run(
        tools_report.report_render_snapshot({"a": 1.0}, HELLO_WORLD_CONFIG, "../../etc/evil.html")
    )
    assert result["status"] == "failed"
    assert "traversal" in result["error"]
