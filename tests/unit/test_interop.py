"""The sysml2kit engine surface: run_link over a config payload."""

import math
from pathlib import Path

import pytest
import yaml

from opensatcom.core.constants import EARTH_RADIUS_M
from opensatcom.interop import run_link

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def payload():
    with open(REPO / "examples" / "example_config.yaml") as fh:
        config = yaml.safe_load(fh)
    config["snapshot"] = {"elev_deg": 40.0}
    return config


def _slant_range(ground_alt_m: float, sat_alt_m: float, elev_deg: float) -> float:
    r_g = EARTH_RADIUS_M + ground_alt_m
    r_s = EARTH_RADIUS_M + sat_alt_m
    el = math.radians(elev_deg)
    return math.sqrt(r_s**2 - (r_g * math.cos(el)) ** 2) - r_g * math.sin(el)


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


def test_null_elevation_is_missing(payload):
    payload["snapshot"]["elev_deg"] = None
    with pytest.raises(ValueError, match="elev_deg"):
        run_link(payload)


def test_null_azimuth_takes_the_default(payload):
    base = run_link(payload)
    payload["snapshot"]["az_deg"] = None
    assert run_link(payload)["link_margin_db"] == base["link_margin_db"]


@pytest.mark.parametrize("elev", [-10.0, 91.0, float("nan")])
def test_elevation_outside_0_to_90_rejected(payload, elev):
    payload["snapshot"]["elev_deg"] = elev
    with pytest.raises(ValueError, match="elev_deg"):
        run_link(payload)


@pytest.mark.parametrize("range_m", [0.0, -1.0])
def test_non_positive_range_rejected(payload, range_m):
    payload["snapshot"]["range_m"] = range_m
    with pytest.raises(ValueError, match="range_m"):
        run_link(payload)


def test_unknown_snapshot_key_rejected(payload):
    payload["snapshot"]["rain_rate"] = 50.0
    with pytest.raises(ValueError, match="rain_rate"):
        run_link(payload)


def test_downlink_default_range_is_the_slant_range(payload):
    metrics = run_link(payload)
    assert metrics["range_m"] == pytest.approx(_slant_range(50.0, 550e3, 40.0), rel=1e-12)


def test_uplink_default_range_uses_the_ground_terminal(payload):
    payload["scenario"]["direction"] = "uplink"
    terminals = payload["terminals"]
    terminals["tx"], terminals["rx"] = terminals["rx"], terminals["tx"]
    terminals["rx"]["system_noise_temp_k"] = 500.0
    payload["antenna"]["tx"], payload["antenna"]["rx"] = (
        payload["antenna"]["rx"],
        payload["antenna"]["tx"],
    )
    metrics = run_link(payload)
    assert metrics["range_m"] == pytest.approx(_slant_range(50.0, 550e3, 40.0), rel=1e-12)
    assert math.isfinite(metrics["link_margin_db"])


def test_run_link_rain_moves_margin(payload):
    payload["propagation"]["components"].append({"type": "rain"})
    clear = run_link(payload)["link_margin_db"]
    payload["snapshot"]["rain_rate_mm_per_hr"] = 20.0
    rainy = run_link(payload)["link_margin_db"]
    assert rainy < clear


def test_rain_rate_without_a_rain_component_rejected(payload):
    payload["snapshot"]["rain_rate_mm_per_hr"] = 50.0
    with pytest.raises(ValueError, match="rain"):
        run_link(payload)


def test_availability_target_scales_the_rain_fade(payload):
    payload["propagation"]["components"].append({"type": "rain", "rain_rate_mm_per_hr": 40.0})
    payload["snapshot"]["availability_target"] = 0.99
    lenient = run_link(payload)["rain_attenuation_db"]
    payload["snapshot"]["availability_target"] = 0.9999
    strict = run_link(payload)["rain_attenuation_db"]
    assert strict > lenient > 0.0


def test_availability_target_without_a_fade_component_rejected(payload):
    payload["snapshot"]["availability_target"] = 0.999
    with pytest.raises(ValueError, match="availability_target"):
        run_link(payload)


def test_breakdown_scalars_are_returned(payload):
    metrics = run_link(payload)
    for key in ("fspl_db", "rain_attenuation_db", "rx_system_temp_k", "tx_antenna_gain_dbi"):
        assert isinstance(metrics[key], float), key


def test_engine_entry_point_declared():
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        tomllib = pytest.importorskip("tomli")
    with open(REPO / "pyproject.toml", "rb") as fh:
        project = tomllib.load(fh)["project"]
    engines = project["entry-points"]["sysml2kit.engines"]
    assert engines["opensatcom-link"] == "opensatcom.interop:run_link"


@pytest.mark.parametrize("availability", [99.9, 1.0, 0.0, -0.5])
def test_availability_target_must_be_a_fraction(payload, availability):
    payload["propagation"]["components"].append({"type": "rain", "rain_rate_mm_per_hr": 40.0})
    payload["snapshot"]["availability_target"] = availability
    with pytest.raises(ValueError, match="availability_target"):
        run_link(payload)


def test_negative_rain_rate_rejected(payload):
    payload["propagation"]["components"].append({"type": "rain", "rain_rate_mm_per_hr": 40.0})
    payload["snapshot"]["rain_rate_mm_per_hr"] = -5.0
    with pytest.raises(ValueError, match="rain_rate_mm_per_hr"):
        run_link(payload)


def test_space_terminal_at_ground_height_rejected(payload):
    payload["terminals"]["tx"]["alt_m"] = 50.0  # same height as the ground terminal
    with pytest.raises(ValueError, match="above"):
        run_link(payload)


def test_geometry_section_supplies_the_snapshot_defaults(payload):
    payload["geometry"] = {"elev_deg": 25.0, "az_deg": 180.0}
    del payload["snapshot"]
    metrics = run_link(payload)
    assert metrics["elev_deg"] == 25.0
    assert metrics["az_deg"] == 180.0
    assert metrics["range_m"] == pytest.approx(_slant_range(50.0, 550e3, 25.0), rel=1e-12)


def test_snapshot_values_override_the_geometry_section(payload):
    payload["geometry"] = {"elev_deg": 25.0, "az_deg": 180.0}
    metrics = run_link(payload)  # snapshot sets elev_deg = 40 only
    assert metrics["elev_deg"] == 40.0
    assert metrics["az_deg"] == 180.0


def test_azimuth_is_reported(payload):
    assert run_link(payload)["az_deg"] == 0.0
    payload["snapshot"]["az_deg"] = 90.0
    assert run_link(payload)["az_deg"] == 90.0
