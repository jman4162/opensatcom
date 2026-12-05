"""The link engine hands the ground station and polarization to propagation."""

from __future__ import annotations

from dataclasses import replace

import pytest

from opensatcom.antenna.parametric import ParametricAntenna
from opensatcom.core.models import (
    LinkInputs,
    PropagationConditions,
    RFChainModel,
    Scenario,
    Terminal,
)
from opensatcom.link.engine import DefaultLinkEngine
from opensatcom.propagation.composite import CompositePropagation
from opensatcom.propagation.fspl import FreeSpacePropagation
from opensatcom.propagation.rain import RainAttenuationP618


def _inputs(direction: str, ground: Terminal, pol: str = "RHCP") -> LinkInputs:
    sat = Terminal("sat", 0.0, 0.0, 35_786_000.0, system_noise_temp_k=500.0)
    tx, rx = (sat, ground) if direction == "downlink" else (ground, sat)
    return LinkInputs(
        tx_terminal=tx,
        rx_terminal=rx,
        scenario=Scenario("s", direction, 20e9, 36e6, pol, "ebn0_db", 0.0),
        tx_antenna=ParametricAntenna(40.0),
        rx_antenna=ParametricAntenna(40.0),
        propagation=CompositePropagation(
            [FreeSpacePropagation(), RainAttenuationP618(availability_target=0.999)]
        ),
        rf_chain=RFChainModel(10.0, 0.0, 200.0),
    )


def _rain(li: LinkInputs, cond: PropagationConditions | None = None) -> float:
    cond = cond or PropagationConditions(rain_rate_mm_per_hr=42.0)
    out = DefaultLinkEngine().evaluate_snapshot(30.0, 0.0, 38_000e3, li, cond)
    assert out.breakdown is not None
    return out.breakdown["rain_attenuation_db"]


class TestGroundStationConditions:
    @pytest.mark.parametrize("direction", ["downlink", "uplink"])
    def test_ground_latitude_reaches_rain_model(self, direction: str) -> None:
        tropic = _rain(_inputs(direction, Terminal("gs", 10.0, 0.0, 0.0, 150.0)))
        north = _rain(_inputs(direction, Terminal("gs", 60.0, 0.0, 0.0, 150.0)))
        assert tropic > north

    def test_ground_height_reaches_rain_model(self) -> None:
        low = _rain(_inputs("downlink", Terminal("gs", 50.0, 0.0, 0.0, 150.0)))
        high = _rain(_inputs("downlink", Terminal("gs", 50.0, 0.0, 2000.0, 150.0)))
        assert high < low

    def test_polarization_tilt_reaches_rain_model(self) -> None:
        gs = Terminal("gs", 40.0, 0.0, 0.0, 150.0)
        h = _rain(_inputs("downlink", gs, "H"))
        v = _rain(_inputs("downlink", gs, "V"))
        c = _rain(_inputs("downlink", gs, "RHCP"))
        assert h > c > v

    def test_explicit_conditions_win(self) -> None:
        gs = Terminal("gs", 10.0, 0.0, 0.0, 150.0)
        li = _inputs("downlink", gs)
        forced = PropagationConditions(rain_rate_mm_per_hr=42.0, station_lat_deg=60.0)
        north = _rain(replace(li, rx_terminal=replace(gs, lat_deg=60.0)))
        assert _rain(li, forced) == pytest.approx(north)
