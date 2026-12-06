"""Config schema: unknown keys are errors, and every accepted key does something."""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from opensatcom.cli.builders import build_link_inputs_from_config
from opensatcom.io.config_loader import ProjectConfig

BASE: dict[str, Any] = {
    "project": {"name": "strict", "seed": 7, "output_dir": "./runs"},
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
        "tx": {"name": "sat", "lat_deg": 47.0, "lon_deg": -122.0, "alt_m": 550e3},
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
    "rf_chain": {"tx_power_w": 200.0, "tx_losses_db": 2.0, "rx_noise_temp_k": 0.0},
    "propagation": {"model": "composite", "components": [{"type": "fspl"}]},
}


def _cfg(**patches: Any) -> dict[str, Any]:
    """BASE with dotted-path patches applied (``antenna__tx__model="pam"``)."""
    cfg = copy.deepcopy(BASE)
    for dotted, value in patches.items():
        node = cfg
        *parents, leaf = dotted.split("__")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return cfg


def _validate(cfg: dict[str, Any]) -> ProjectConfig:
    return ProjectConfig.model_validate(cfg)


class TestUnknownKeysRejected:
    @pytest.mark.parametrize(
        "dotted",
        [
            "projekt",
            "project__sede",
            "scenario__freq_ghz",
            "terminals__rx__noise_temp_k",
            "antenna__tx__parametric__gain_db",
            "rf_chain__tx_power_dbw",
            "modem__acm",
            "world__trajectories",
        ],
    )
    def test_typo_is_an_error(self, dotted: str) -> None:
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            _validate(_cfg(**{dotted: 1.0}))

    def test_unsupported_pam_impairments_rejected(self) -> None:
        cfg = _cfg(antenna__tx={"model": "pam", "pam": {"nx": 4, "ny": 4, "impairments": {}}})
        with pytest.raises(ValidationError, match="impairments"):
            _validate(cfg)

    def test_unknown_propagation_component_field_rejected(self) -> None:
        cfg = _cfg(propagation__components=[{"type": "fspl", "climate_region": "K"}])
        with pytest.raises(ValidationError):
            _validate(cfg)


class TestEnumerations:
    @pytest.mark.parametrize(
        ("dotted", "value"),
        [
            ("scenario__polarization", "circular"),
            ("scenario__rx_polarization", "X"),
            ("scenario__required_metric", "snr_db"),
            ("antenna__tx__model", "horn"),
            ("antenna__tx__parametric__scan_loss_model", "cos2"),
            ("propagation__model", "sum"),
        ],
    )
    def test_value_outside_the_set_rejected(self, dotted: str, value: str) -> None:
        with pytest.raises(ValidationError):
            _validate(_cfg(**{dotted: value}))

    def test_unknown_propagation_type_rejected(self) -> None:
        with pytest.raises(ValidationError):
            _validate(_cfg(propagation__components=[{"type": "fog"}]))


class TestAntennaPlumbing:
    def test_pam_model_needs_a_pam_section(self) -> None:
        with pytest.raises(ValidationError, match="pam"):
            _validate(_cfg(antenna__tx={"model": "pam"}))

    def test_scan_loss_model_reaches_the_antenna(self) -> None:
        cfg = _validate(
            _cfg(antenna__tx__parametric={"gain_dbi": 30.0, "scan_loss_model": "cosine"})
        )
        ant = build_link_inputs_from_config(cfg).tx_antenna
        g = ant.gain_dbi(np.array([60.0]), np.array([0.0]), 19.7e9)[0]
        assert g == pytest.approx(30.0 + 10.0 * math.log10(0.5), abs=1e-9)

    def test_pam_taper_and_steering_reach_the_antenna(self) -> None:
        pam = {
            "nx": 8,
            "ny": 8,
            "taper": {"type": "taylor", "sidelobe_db": 30.0},
            "steering": {"theta_deg": 20.0, "phi_deg": 0.0},
        }
        cfg = _validate(_cfg(antenna__tx={"model": "pam", "pam": pam}))
        ant = build_link_inputs_from_config(cfg).tx_antenna
        assert ant.taper == ("taylor", 30.0)  # type: ignore[attr-defined]
        assert ant.steering == (20.0, 0.0)  # type: ignore[attr-defined]

    def test_pam_taper_by_name(self) -> None:
        pam = {"nx": 4, "ny": 4, "taper": "hamming"}
        cfg = _validate(_cfg(antenna__tx={"model": "pam", "pam": pam}))
        assert build_link_inputs_from_config(cfg).tx_antenna.taper == "hamming"  # type: ignore[attr-defined]

    def test_pam_taper_missing_sidelobe_rejected(self) -> None:
        pam = {"nx": 4, "ny": 4, "taper": {"type": "taylor"}}
        with pytest.raises(ValidationError, match="sidelobe_db"):
            _validate(_cfg(antenna__tx={"model": "pam", "pam": pam}))

    def test_pointing_reaches_link_inputs(self) -> None:
        cfg = _validate(
            _cfg(
                antenna__tx__pointing={"mode": "track"},
                antenna__rx__pointing={
                    "mode": "fixed",
                    "boresight_az_deg": 10.0,
                    "boresight_el_deg": 40.0,
                },
            )
        )
        li = build_link_inputs_from_config(cfg)
        assert li.tx_pointing is not None and li.tx_pointing.mode == "track"
        assert li.rx_pointing is not None
        assert (li.rx_pointing.mode, li.rx_pointing.boresight_az_deg) == ("fixed", 10.0)
        assert li.rx_pointing.boresight_el_deg == 40.0

    def test_pointing_mode_rejected_when_unknown(self) -> None:
        with pytest.raises(ValidationError):
            _validate(_cfg(antenna__tx__pointing={"mode": "spin"}))

    def test_coupling_kind_and_source_are_enumerated(self) -> None:
        coupling = {"enabled": True, "artifact_path": "x.npz", "pattern_kind": "active"}
        with pytest.raises(ValidationError):
            _validate(_cfg(antenna__tx__coupling=coupling))
        coupling = {"enabled": True, "artifact_path": "x.npz", "source": "hfss"}
        with pytest.raises(ValidationError):
            _validate(_cfg(antenna__tx__coupling=coupling))


class TestScenarioPlumbing:
    def test_data_rate_reaches_the_scenario(self) -> None:
        cfg = _validate(_cfg(scenario__data_rate_bps=150e6))
        assert build_link_inputs_from_config(cfg).scenario.data_rate_bps == 150e6


class TestRFChain:
    def test_stages_with_explicit_scalar_noise_rejected(self) -> None:
        stages = [{"name": "lna", "gain_db": 30.0, "nf_db": 1.0}]
        cfg = _cfg(rf_chain={"tx_power_w": 10.0, "rx_noise_temp_k": 75.0, "stages": stages})
        with pytest.raises(ValidationError, match="stages"):
            _validate(cfg)

    def test_stages_alone_accepted(self) -> None:
        stages = [{"name": "lna", "gain_db": 30.0, "nf_db": 1.0}]
        cfg = _validate(_cfg(rf_chain={"tx_power_w": 10.0, "stages": stages}))
        rf = build_link_inputs_from_config(cfg).rf_chain
        assert rf.rx_noise_temp_k == pytest.approx(290.0 * (10**0.1 - 1.0), rel=1e-6)


class TestPropagationPlumbing:
    def _losses(self, component: dict[str, Any]) -> float:
        from opensatcom.core.models import PropagationConditions

        cfg = _validate(_cfg(propagation__components=[component]))
        prop = build_link_inputs_from_config(cfg).propagation
        cond = PropagationConditions(station_lat_deg=47.6, station_alt_m=50.0)
        return prop.total_path_loss_db(19.7e9, 30.0, 1000e3, cond)

    def test_rain_rate_reaches_the_model(self) -> None:
        light = self._losses(
            {"type": "rain", "availability_target": 0.999, "rain_rate_mm_per_hr": 10.0}
        )
        heavy = self._losses(
            {"type": "rain", "availability_target": 0.999, "rain_rate_mm_per_hr": 80.0}
        )
        assert heavy > light > 0.0

    def test_gas_parameters_reach_the_model(self) -> None:
        dry = self._losses({"type": "gas", "water_vapor_density_g_m3": 1.0})
        wet = self._losses({"type": "gas", "water_vapor_density_g_m3": 20.0})
        assert wet > dry > 0.0

    def test_scintillation_parameters_reach_the_model(self) -> None:
        small = self._losses(
            {"type": "scintillation", "availability_target": 0.999, "antenna_diameter_m": 0.3}
        )
        large = self._losses(
            {"type": "scintillation", "availability_target": 0.999, "antenna_diameter_m": 3.0}
        )
        # Aperture averaging: a larger dish sees smaller scintillation.
        assert small > large > 0.0

    def test_unknown_climate_region_rejected(self) -> None:
        with pytest.raises(ValidationError):
            _validate(_cfg(propagation__components=[{"type": "rain", "climate_region": "Z"}]))


class TestModem:
    def test_acm_policy_is_typed(self) -> None:
        cfg = _validate(
            _cfg(modem={"enabled": True, "acm_policy": {"hysteresis_db": 1.5, "hold_time_s": 4}})
        )
        modem = build_link_inputs_from_config(cfg).modem
        assert modem.acm_policy.hysteresis_db == 1.5
        assert modem.acm_policy.hold_time_s == 4.0

    def test_unknown_acm_key_rejected(self) -> None:
        with pytest.raises(ValidationError):
            _validate(_cfg(modem={"enabled": True, "acm_policy": {"hysteresis": 1.5}}))

    def test_only_the_built_in_table(self) -> None:
        with pytest.raises(ValidationError):
            _validate(_cfg(modem={"enabled": True, "modcod_table": "dvbs2x"}))


class TestWorldAndTrades:
    def test_tle_trajectory_needs_both_lines(self) -> None:
        with pytest.raises(ValidationError):
            _validate(_cfg(world={"trajectory": {"type": "tle", "tle_line1": "1 ..."}}))

    def test_unknown_trajectory_type_rejected(self) -> None:
        with pytest.raises(ValidationError):
            _validate(_cfg(world={"trajectory": {"type": "kepler"}}))

    def test_time_window_must_be_increasing(self) -> None:
        with pytest.raises(ValidationError, match="t1_s"):
            _validate(_cfg(world={"t0_s": 100.0, "t1_s": 50.0}))

    def test_trades_bounds_validated(self) -> None:
        cfg = _validate(_cfg(trades={"parameters": {"tx_power_w": [10.0, 100.0]}}))
        assert cfg.trades is not None
        assert cfg.trades.parameters == {"tx_power_w": (10.0, 100.0)}
        with pytest.raises(ValidationError, match="low"):
            _validate(_cfg(trades={"parameters": {"tx_power_w": [100.0, 10.0]}}))
        with pytest.raises(ValidationError):
            _validate(_cfg(trades={"parameters": {"tx_power_w": [1.0, 2.0, 3.0]}}))

    def test_geometry_section(self) -> None:
        cfg = _validate(_cfg(geometry={"elev_deg": 25.0, "az_deg": 180.0}))
        assert cfg.geometry is not None
        assert (cfg.geometry.elev_deg, cfg.geometry.az_deg) == (25.0, 180.0)
        with pytest.raises(ValidationError):
            _validate(_cfg(geometry={"elev_deg": 95.0}))


class TestCrossSectionChecks:
    """Combinations that would only fail inside a run are schema errors."""

    def test_receive_system_temperature_required(self) -> None:
        cfg = _cfg()
        del cfg["terminals"]["rx"]["system_noise_temp_k"]
        with pytest.raises(ValidationError, match="system_noise_temp_k"):
            _validate(cfg)

    def test_receive_temperature_from_rf_chain_accepted(self) -> None:
        cfg = _cfg(rf_chain__rx_noise_temp_k=290.0)
        del cfg["terminals"]["rx"]["system_noise_temp_k"]
        _validate(cfg)

    def test_receive_temperature_from_stages_accepted(self) -> None:
        stages = [{"name": "lna", "gain_db": 30.0, "nf_db": 1.0}]
        cfg = _cfg(rf_chain={"tx_power_w": 10.0, "stages": stages})
        del cfg["terminals"]["rx"]["system_noise_temp_k"]
        _validate(cfg)

    @pytest.mark.parametrize("value", [0.0, -1.0])
    def test_throughput_requirement_must_be_positive(self, value: float) -> None:
        cfg = _cfg(
            scenario__required_metric="throughput_mbps",
            scenario__required_value=value,
            modem={"enabled": True},
        )
        with pytest.raises(ValidationError, match="required_value"):
            _validate(cfg)

    def test_throughput_requirement_needs_a_modem(self) -> None:
        cfg = _cfg(scenario__required_metric="throughput_mbps", scenario__required_value=10.0)
        with pytest.raises(ValidationError, match="modem"):
            _validate(cfg)

    def test_nadir_pointing_on_the_ground_end_rejected(self) -> None:
        cfg = _cfg(antenna__rx__pointing={"mode": "nadir"})  # rx is the ground end
        with pytest.raises(ValidationError, match="nadir"):
            _validate(cfg)

    def test_fixed_pointing_on_the_space_end_rejected(self) -> None:
        cfg = _cfg(antenna__tx__pointing={"mode": "fixed"})  # tx is the satellite
        with pytest.raises(ValidationError, match="fixed"):
            _validate(cfg)

    def test_pointing_ends_follow_the_direction(self) -> None:
        # On an uplink the tx end is on the ground, so fixed pointing is valid there.
        cfg = _cfg(scenario__direction="uplink", antenna__tx__pointing={"mode": "fixed"})
        cfg["terminals"]["tx"], cfg["terminals"]["rx"] = (
            cfg["terminals"]["rx"],
            cfg["terminals"]["tx"],
        )
        cfg["terminals"]["rx"]["system_noise_temp_k"] = 500.0
        _validate(cfg)

    def test_coupling_freq_hz_needs_the_json_source(self) -> None:
        coupling = {"enabled": True, "artifact_path": "a.npz", "freq_hz": 28e9}
        with pytest.raises(ValidationError, match="freq_hz"):
            _validate(_cfg(antenna__tx__coupling=coupling))


class TestScenarioModel:
    @pytest.mark.parametrize("value", [0.0, -1.0])
    def test_throughput_requirement_must_be_positive(self, value: float) -> None:
        from opensatcom.core.models import Scenario

        with pytest.raises(ValueError, match="required_value"):
            Scenario("s", "downlink", 20e9, 100e6, "RHCP", "throughput_mbps", value)
