"""Tests for batch runner."""

import math

import pandas as pd
import pytest
import yaml

from opensatcom.trades.batch import BatchRunner


class TestBatchRunner:
    def test_evaluates_cases(self) -> None:
        cases = pd.DataFrame({
            "freq_hz": [12e9, 20e9, 30e9],
            "tx_power_w": [100.0, 100.0, 100.0],
        })
        runner = BatchRunner()
        results = runner.run(cases)
        assert len(results) == 3
        assert "margin_db" in results.columns
        assert "eirp_dbw" in results.columns
        assert "cn0_dbhz" in results.columns

    def test_margin_varies_with_frequency(self) -> None:
        cases = pd.DataFrame({
            "freq_hz": [4e9, 12e9, 30e9],
            "tx_power_w": [100.0, 100.0, 100.0],
        })
        runner = BatchRunner()
        results = runner.run(cases)
        margins = results["margin_db"].tolist()
        # Higher frequency = more path loss = lower margin
        assert margins[0] > margins[1] > margins[2]

    def test_preserves_input_columns(self) -> None:
        cases = pd.DataFrame({
            "freq_hz": [12e9],
            "tx_power_w": [100.0],
        })
        runner = BatchRunner()
        results = runner.run(cases)
        assert "freq_hz" in results.columns
        assert "tx_power_w" in results.columns


BASE_CONFIG = {
    "project": {"name": "batch"},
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
    "rf_chain": {"tx_power_w": 100.0},
    "propagation": {"components": [{"type": "fspl"}]},
}


class TestBaseConfigOverrides:
    def test_dotted_path_overrides_apply(self) -> None:
        cases = pd.DataFrame({"antenna.tx.parametric.gain_dbi": [30.0, 33.0]})
        r = BatchRunner().run(cases, base_config=BASE_CONFIG)
        assert r["eirp_dbw"][1] - r["eirp_dbw"][0] == pytest.approx(3.0, abs=1e-9)

    def test_alias_and_dotted_path_are_the_same_parameter(self) -> None:
        a = BatchRunner().run(pd.DataFrame({"tx_power_w": [400.0]}), base_config=BASE_CONFIG)
        b = BatchRunner().run(
            pd.DataFrame({"rf_chain.tx_power_w": [400.0]}), base_config=BASE_CONFIG
        )
        assert a["eirp_dbw"][0] == pytest.approx(b["eirp_dbw"][0], abs=1e-12)
        assert a["eirp_dbw"][0] == pytest.approx(10 * math.log10(400.0) + 30.0, abs=1e-9)

    def test_unknown_parameter_rejected(self) -> None:
        with pytest.raises(ValueError, match="tx_pwr"):
            BatchRunner().run(pd.DataFrame({"tx_pwr": [1.0]}), base_config=BASE_CONFIG)

    def test_misspelt_dotted_path_rejected(self) -> None:
        with pytest.raises(ValueError, match="gain_db"):
            BatchRunner().run(
                pd.DataFrame({"antenna.tx.parametric.gain_db": [1.0]}), base_config=BASE_CONFIG
            )

    def test_list_index_in_path(self) -> None:
        base = {
            **BASE_CONFIG,
            "propagation": {
                "components": [
                    {"type": "fspl"},
                    {"type": "rain", "availability_target": 0.999, "rain_rate_mm_per_hr": 10.0},
                ]
            },
        }
        cases = pd.DataFrame({"propagation.components.1.rain_rate_mm_per_hr": [10.0, 60.0]})
        r = BatchRunner().run(cases, base_config=base)
        assert r["path_loss_db"][1] > r["path_loss_db"][0]

    def test_geometry_from_terminals_unless_elev_is_a_parameter(self) -> None:
        r = BatchRunner().run(pd.DataFrame({"tx_power_w": [100.0]}), base_config=BASE_CONFIG)
        assert 70.0 < r["elev_deg"][0] < 80.0
        r = BatchRunner().run(pd.DataFrame({"elev_deg": [20.0, 60.0]}), base_config=BASE_CONFIG)
        assert list(r["elev_deg"]) == [20.0, 60.0]
        assert r["range_m"][0] > r["range_m"][1]

    def test_modem_results_carry_throughput(self) -> None:
        base = {**BASE_CONFIG, "modem": {"enabled": True}}
        r = BatchRunner().run(pd.DataFrame({"tx_power_w": [10.0, 400.0]}), base_config=base)
        assert r["throughput_mbps"][1] >= r["throughput_mbps"][0] > 0.0
        assert r["selected_modcod"].map(bool).all()

    def test_base_config_path_is_used(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        path = tmp_path / "base.yaml"
        path.write_text(yaml.dump(BASE_CONFIG))
        a = BatchRunner(base_config_path=str(path)).run(pd.DataFrame({"tx_power_w": [50.0]}))
        b = BatchRunner().run(pd.DataFrame({"tx_power_w": [50.0]}), base_config=BASE_CONFIG)
        assert a["margin_db"][0] == pytest.approx(b["margin_db"][0], abs=1e-12)


class TestBuiltInBase:
    def test_unknown_name_rejected_without_a_base(self) -> None:
        with pytest.raises(ValueError, match="frequency"):
            BatchRunner().run(pd.DataFrame({"frequency": [12e9]}))

    def test_gain_aliases(self) -> None:
        r = BatchRunner().run(pd.DataFrame({"tx_gain_dbi": [30.0, 36.0]}))
        assert r["eirp_dbw"][1] - r["eirp_dbw"][0] == pytest.approx(6.0, abs=1e-9)

    def test_rx_noise_temperature_alias_moves_cn0(self) -> None:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error")  # the alias must not be overridden (and warned about)
            r = BatchRunner().run(pd.DataFrame({"rx_noise_temp_k": [100.0, 1000.0]}))
        assert r["cn0_dbhz"][0] - r["cn0_dbhz"][1] == pytest.approx(10.0, abs=1e-9)


class TestNullSections:
    def test_path_through_a_null_section_is_created(self) -> None:
        from opensatcom.trades.batch import apply_case

        merged = apply_case({"geometry": None}, {"geometry.elev_deg": 30.0})
        assert merged == {"geometry": {"elev_deg": 30.0}}

    def test_path_through_a_scalar_is_rejected(self) -> None:
        from opensatcom.trades.batch import apply_case

        with pytest.raises(ValueError, match="rf_chain.tx_power_w"):
            apply_case({"rf_chain": {"tx_power_w": 10.0}}, {"rf_chain.tx_power_w.x": 1.0})
