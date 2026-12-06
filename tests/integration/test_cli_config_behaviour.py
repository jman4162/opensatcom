"""CLI commands honour the config: geometry, world switches, seeds, base configs."""

from __future__ import annotations

import argparse
import copy
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from opensatcom.cli.main import (
    build_parser,
    cmd_batch,
    cmd_beammap,
    cmd_doe,
    cmd_mission,
    cmd_report,
    cmd_run,
)
from opensatcom.core.constants import EARTH_RADIUS_M
from opensatcom.io.config_loader import load_config

BASE: dict[str, Any] = {
    "project": {"name": "cli", "seed": 42},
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
        # Satellite 1 degree of latitude south of the user: high elevation.
        "tx": {"name": "sat", "lat_deg": 46.6, "lon_deg": -122.3, "alt_m": 550e3},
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
    "rf_chain": {"tx_power_w": 200.0, "tx_losses_db": 2.0},
    "propagation": {"components": [{"type": "fspl"}]},
}


def _write(tmp_path: Path, cfg: dict[str, Any], name: str = "config.yaml") -> Path:
    cfg = copy.deepcopy(cfg)
    cfg["project"]["output_dir"] = str(tmp_path / "runs")
    path = tmp_path / name
    path.write_text(yaml.dump(cfg))
    return path


def _results(tmp_path: Path) -> pd.DataFrame:
    (run_dir,) = (tmp_path / "runs").iterdir()
    return pd.read_parquet(run_dir / "results.parquet")


@pytest.mark.integration
class TestRunGeometry:
    def test_geometry_comes_from_the_terminals(self, tmp_path: Path) -> None:
        cmd_run(argparse.Namespace(config=str(_write(tmp_path, BASE))))
        row = _results(tmp_path).iloc[0]
        # One degree of arc south at 550 km: well above 30 deg, azimuth south.
        assert 70.0 < row["elev_deg"] < 80.0
        assert row["az_deg"] == pytest.approx(180.0, abs=0.5)
        assert 550e3 < row["range_m"] < 600e3

    def test_geometry_section_overrides(self, tmp_path: Path) -> None:
        cfg = {**BASE, "geometry": {"elev_deg": 30.0, "az_deg": 90.0}}
        cmd_run(argparse.Namespace(config=str(_write(tmp_path, cfg))))
        row = _results(tmp_path).iloc[0]
        assert row["elev_deg"] == 30.0
        assert row["az_deg"] == 90.0
        r_g = EARTH_RADIUS_M + 50.0
        r_s = EARTH_RADIUS_M + 550e3
        el = math.radians(30.0)
        expected = math.sqrt(r_s**2 - (r_g * math.cos(el)) ** 2) - r_g * math.sin(el)
        assert row["range_m"] == pytest.approx(expected, rel=1e-9)

    def test_satellite_below_the_horizon_is_an_error(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cfg = copy.deepcopy(BASE)
        cfg["terminals"]["tx"].update(lat_deg=0.0, lon_deg=0.0)
        with pytest.raises(SystemExit) as exc:
            cmd_run(argparse.Namespace(config=str(_write(tmp_path, cfg))))
        assert exc.value.code == 2
        assert "horizon" in capsys.readouterr().err

    def test_modem_results_include_throughput(self, tmp_path: Path) -> None:
        cfg = {**BASE, "modem": {"enabled": True}}
        cmd_run(argparse.Namespace(config=str(_write(tmp_path, cfg))))
        row = _results(tmp_path).iloc[0]
        assert row["throughput_mbps"] > 0.0
        assert isinstance(row["selected_modcod"], str) and row["selected_modcod"]

    def test_report_on_modem_results(self, tmp_path: Path) -> None:
        cfg = {**BASE, "modem": {"enabled": True}}
        cmd_run(argparse.Namespace(config=str(_write(tmp_path, cfg))))
        (run_dir,) = (tmp_path / "runs").iterdir()
        cmd_report(argparse.Namespace(results=str(run_dir / "results.parquet"), format="html"))
        assert "selected_modcod" not in (run_dir / "results.html").read_text()


@pytest.mark.integration
class TestMissionSwitches:
    def test_disabled_world_refuses_to_run(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cfg = {**BASE, "world": {"enabled": False, "t1_s": 10.0}}
        with pytest.raises(SystemExit) as exc:
            cmd_mission(argparse.Namespace(config=str(_write(tmp_path, cfg))))
        assert exc.value.code == 2
        assert "enabled" in capsys.readouterr().err

    def test_tle_without_sgp4_is_an_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setitem(sys.modules, "sgp4", None)
        monkeypatch.setitem(sys.modules, "sgp4.api", None)
        traj = {"type": "tle", "tle_line1": "1 x", "tle_line2": "2 x"}
        cfg = {**BASE, "world": {"t1_s": 10.0, "trajectory": traj}}
        with pytest.raises(SystemExit) as exc:
            cmd_mission(argparse.Namespace(config=str(_write(tmp_path, cfg))))
        assert exc.value.code == 2
        assert "sgp4" in capsys.readouterr().err

    def test_include_plots_false_writes_no_plots(self, tmp_path: Path) -> None:
        cfg = {
            **BASE,
            "world": {"t1_s": 20.0},
            "reports": {"include_plots": False},
        }
        cmd_mission(argparse.Namespace(config=str(_write(tmp_path, cfg))))
        (run_dir,) = (tmp_path / "runs").iterdir()
        assert not list((run_dir / "plots").glob("*.png"))
        assert "data:image/png" not in (run_dir / "report.html").read_text()

    def test_mission_results_record_visibility_and_throughput(self, tmp_path: Path) -> None:
        cfg = {**BASE, "world": {"t1_s": 30.0}, "modem": {"enabled": True}}
        cmd_mission(argparse.Namespace(config=str(_write(tmp_path, cfg))))
        df = _results(tmp_path)
        assert {"visible", "throughput_mbps", "selected_modcod"} <= set(df.columns)
        assert df["visible"].dtype == bool
        assert (df.loc[~df["visible"], "throughput_mbps"] == 0.0).all()
        assert df.loc[df["visible"], "selected_modcod"].map(bool).all()


TRADES_CFG: dict[str, Any] = {
    **BASE,
    "trades": {"parameters": {"tx_power_w": [10.0, 400.0], "freq_hz": [12e9, 30e9]}},
}


@pytest.mark.integration
class TestDoeAndBatch:
    def _doe(self, tmp_path: Path, seed: int) -> pd.DataFrame:
        cfg = copy.deepcopy(TRADES_CFG)
        cfg["project"]["seed"] = seed
        path = _write(tmp_path, cfg)
        cmd_doe(argparse.Namespace(config=str(path), n=6, method="lhs"))
        return pd.read_parquet(tmp_path / "cases.parquet")

    def test_doe_seed_comes_from_the_project(self, tmp_path: Path) -> None:
        a = self._doe(tmp_path, 1)
        b = self._doe(tmp_path, 1)
        c = self._doe(tmp_path, 2)
        pd.testing.assert_frame_equal(a, b)
        assert not a.equals(c)

    def test_doe_rejects_inverted_bounds(self, tmp_path: Path) -> None:
        cfg = {**BASE, "trades": {"parameters": {"tx_power_w": [400.0, 10.0]}}}
        with pytest.raises(SystemExit) as exc:
            cmd_doe(argparse.Namespace(config=str(_write(tmp_path, cfg)), n=4, method="lhs"))
        assert exc.value.code == 2

    def test_batch_uses_the_base_config(self, tmp_path: Path) -> None:
        path = _write(tmp_path, TRADES_CFG)
        cmd_doe(argparse.Namespace(config=str(path), n=4, method="lhs"))
        cases = tmp_path / "cases.parquet"
        cmd_batch(argparse.Namespace(cases=str(cases), parallel=False, config=str(path)))
        df = pd.read_parquet(tmp_path / "results.parquet")
        # EIRP = P + G_tx - losses, from the config (30 dBi, 2 dB) and the case power.
        expected = 10.0 * df["tx_power_w"].map(math.log10) + 30.0 - 2.0
        pd.testing.assert_series_equal(df["eirp_dbw"], expected, check_names=False)
        assert {"elev_deg", "range_m"} <= set(df.columns)


@pytest.mark.integration
class TestReportCommand:
    def test_mission_report_keeps_visibility_apart_from_outage(self, tmp_path: Path) -> None:
        cfg = {**BASE, "world": {"t1_s": 30.0}, "modem": {"enabled": True}}
        cmd_mission(argparse.Namespace(config=str(_write(tmp_path, cfg))))
        (run_dir,) = (tmp_path / "runs").iterdir()
        cmd_report(argparse.Namespace(results=str(run_dir / "results.parquet"), format="html"))
        page = (run_dir / "results.html").read_text()
        for key in ("visibility", "link_availability", "not_visible_seconds"):
            assert f"<td>{key}</td>" in page

    def test_pdf_is_not_offered(self) -> None:
        with pytest.raises(SystemExit) as exc:
            build_parser().parse_args(["report", "results.parquet", "--format", "pdf"])
        assert exc.value.code == 2

    def test_version_flag_reports_the_package_version(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        import opensatcom

        with pytest.raises(SystemExit):
            build_parser().parse_args(["--version"])
        assert capsys.readouterr().out.strip() == f"opensatcom {opensatcom.__version__}"


def _snapshot(tmp_path: Path) -> Path:
    (run_dir,) = (tmp_path / "runs").iterdir()
    return run_dir / "config_snapshot.yaml"


@pytest.mark.integration
class TestConfigSnapshotReloads:
    """A run's config_snapshot.yaml is itself a valid config."""

    def test_run_with_rf_stages(self, tmp_path: Path) -> None:
        cfg = copy.deepcopy(BASE)
        cfg["rf_chain"] = {
            "tx_power_w": 200.0,
            "stages": [{"name": "lna", "gain_db": 30.0, "nf_db": 1.0}],
        }
        del cfg["terminals"]["rx"]["system_noise_temp_k"]
        cmd_run(argparse.Namespace(config=str(_write(tmp_path, cfg))))
        reloaded = load_config(_snapshot(tmp_path))
        assert reloaded.rf_chain.stages is not None

    def test_beammap_with_grid_ranges(self, tmp_path: Path) -> None:
        example = Path(__file__).resolve().parents[2] / "examples" / "multibeam_config.yaml"
        cfg = yaml.safe_load(example.read_text())
        cmd_beammap(argparse.Namespace(config=str(_write(tmp_path, cfg))))
        reloaded = load_config(_snapshot(tmp_path))
        assert reloaded.payload is not None
        assert tuple(reloaded.payload.grid_az_range) == tuple(cfg["payload"]["grid_az_range"])


@pytest.mark.integration
class TestBeammapDirection:
    def test_uplink_is_rejected(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        example = Path(__file__).resolve().parents[2] / "examples" / "multibeam_config.yaml"
        cfg = yaml.safe_load(example.read_text())
        cfg["scenario"]["direction"] = "uplink"
        terminals = cfg["terminals"]
        terminals["tx"], terminals["rx"] = terminals["rx"], terminals["tx"]
        with pytest.raises(SystemExit) as exc:
            cmd_beammap(argparse.Namespace(config=str(_write(tmp_path, cfg))))
        assert exc.value.code == 2
        assert "downlink" in capsys.readouterr().err
