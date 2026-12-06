"""The sysml2kit engine surface: run_link over a config payload."""

import pytest
import yaml

from opensatcom.interop import run_link


@pytest.fixture
def payload():
    with open("examples/example_config.yaml") as fh:
        config = yaml.safe_load(fh)
    config["snapshot"] = {"elev_deg": 40.0}
    return config


def test_run_link_returns_flat_scalars(payload):
    metrics = run_link(payload)
    assert isinstance(metrics["link_margin_db"], float)
    assert "margin_db" not in metrics
    for value in metrics.values():
        assert value is None or isinstance(value, (int, float, str, bool))


def test_run_link_requires_elevation(payload):
    del payload["snapshot"]
    with pytest.raises(ValueError, match="elev_deg"):
        run_link(payload)


def test_run_link_rain_moves_margin(payload):
    payload["propagation"]["components"].append({"type": "rain"})
    clear = run_link(payload)["link_margin_db"]
    payload["snapshot"]["rain_rate_mm_per_hr"] = 20.0
    rainy = run_link(payload)["link_margin_db"]
    assert rainy < clear


def test_engine_entry_point_registered():
    from importlib.metadata import entry_points

    eps = {ep.name: ep.value for ep in entry_points(group="sysml2kit.engines")}
    assert eps["opensatcom-link"] == "opensatcom.interop:run_link"
