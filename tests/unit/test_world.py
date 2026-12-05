"""Tests for WorldSim Tier 1."""

import numpy as np
import pytest

from opensatcom.antenna.parametric import ParametricAntenna
from opensatcom.core.models import (
    LinkInputs,
    OpsPolicy,
    PropagationConditions,
    RFChainModel,
    Scenario,
    Terminal,
)
from opensatcom.propagation.composite import CompositePropagation
from opensatcom.propagation.fspl import FreeSpacePropagation
from opensatcom.world.providers import (
    PrecomputedTrajectory,
    StaticEnvironmentProvider,
)
from opensatcom.world.sim import SimpleWorldSim


@pytest.fixture
def basic_link_inputs() -> LinkInputs:
    tx = Terminal("sat", 0.0, 0.0, 550e3)
    rx = Terminal("ut", 0.0, 0.0, 50.0, system_noise_temp_k=500.0)
    sc = Scenario("dl", "downlink", 12e9, 100e6, "RHCP", "ebn0_db", 6.0)
    ant = ParametricAntenna(gain_dbi=30.0)
    prop = CompositePropagation([FreeSpacePropagation()])
    rf = RFChainModel(tx_power_w=100.0, tx_losses_db=1.0, rx_noise_temp_k=500.0)
    return LinkInputs(tx, rx, sc, ant, ant, prop, rf)


@pytest.fixture
def synthetic_pass() -> PrecomputedTrajectory:
    """20-step synthetic pass from 5 deg to 80 deg and back."""
    n = 20
    times = np.arange(n, dtype=float)
    # Elevation: rise from 5 to 80, then back to 5
    elev = np.concatenate([
        np.linspace(5.0, 80.0, n // 2),
        np.linspace(80.0, 5.0, n // 2),
    ])
    az = np.zeros(n)
    range_m_arr = np.concatenate([
        np.linspace(1500e3, 550e3, n // 2),
        np.linspace(550e3, 1500e3, n // 2),
    ])
    return PrecomputedTrajectory.from_arrays(times, elev, az, range_m_arr)


class TestSimpleWorldSim:
    def test_ops_policy_masks_low_elevation(
        self, basic_link_inputs: LinkInputs, synthetic_pass: PrecomputedTrajectory
    ) -> None:
        ops = OpsPolicy(min_elevation_deg=10.0)
        env = StaticEnvironmentProvider(PropagationConditions())
        sim = SimpleWorldSim()
        out = sim.run(basic_link_inputs, synthetic_pass, ops, env)

        # Steps at 5 deg elevation should be outages
        low_elev_mask = synthetic_pass.pass_data.elev_deg < 10.0
        assert np.all(out.outages_mask[low_elev_mask])

    def test_summary_contains_required_keys(
        self, basic_link_inputs: LinkInputs, synthetic_pass: PrecomputedTrajectory
    ) -> None:
        ops = OpsPolicy(min_elevation_deg=10.0)
        env = StaticEnvironmentProvider(PropagationConditions())
        sim = SimpleWorldSim()
        out = sim.run(basic_link_inputs, synthetic_pass, ops, env)

        required_keys = {
            "availability", "outage_seconds",
            "margin_db_min", "margin_db_mean",
            "margin_db_p05", "margin_db_p50", "margin_db_p95",
            "throughput_mbps_mean",
        }
        assert required_keys.issubset(set(out.summary.keys()))

    def test_availability_calculation(
        self, basic_link_inputs: LinkInputs, synthetic_pass: PrecomputedTrajectory
    ) -> None:
        ops = OpsPolicy(min_elevation_deg=10.0)
        env = StaticEnvironmentProvider(PropagationConditions())
        sim = SimpleWorldSim()
        out = sim.run(basic_link_inputs, synthetic_pass, ops, env)

        # Availability should be between 0 and 1
        assert 0.0 <= out.summary["availability"] <= 1.0
        # Some steps are below 10 deg, so availability < 1
        assert out.summary["availability"] < 1.0
        # But most steps are above 10 deg
        assert out.summary["availability"] > 0.5

    def test_all_above_min_elev(self, basic_link_inputs: LinkInputs) -> None:
        """If all elevations are above min, availability should be 1.0."""
        n = 10
        traj = PrecomputedTrajectory.from_arrays(
            times_s=np.arange(n, dtype=float),
            elev_deg=np.full(n, 45.0),
            az_deg=np.zeros(n),
            range_m=np.full(n, 800e3),
        )
        ops = OpsPolicy(min_elevation_deg=10.0)
        env = StaticEnvironmentProvider(PropagationConditions())
        sim = SimpleWorldSim()
        out = sim.run(basic_link_inputs, traj, ops, env)

        assert out.summary["availability"] == pytest.approx(1.0)
        assert not np.any(out.outages_mask)


def _geometric_pass(elev: np.ndarray, sat_alt_m: float = 550e3) -> PrecomputedTrajectory:
    from opensatcom.geometry.slant import slant_range_m

    rng = np.array([slant_range_m(50.0, sat_alt_m, float(e)) for e in elev])
    return PrecomputedTrajectory.from_arrays(
        np.arange(elev.size, dtype=float), elev, np.zeros(elev.size), rng
    )


class TestVisibilityVersusLinkOutage:
    ENV = StaticEnvironmentProvider(PropagationConditions())

    def test_summary_separates_visibility_from_link_availability(
        self, basic_link_inputs: LinkInputs
    ) -> None:
        from dataclasses import replace

        # 2 steps below the elevation mask, 8 visible; a high requirement
        # makes the 4 lowest visible steps fail the link.
        elev = np.array([5.0, 8.0, 25.0, 30.0, 35.0, 40.0, 60.0, 70.0, 80.0, 85.0])
        traj = _geometric_pass(elev)
        probe = SimpleWorldSim().run(
            basic_link_inputs, traj, OpsPolicy(min_elevation_deg=10.0, max_scan_deg=90.0),
            self.ENV,
        )
        margins = probe.margin_db[2:]
        threshold = float(np.sort(margins)[3] + np.sort(margins)[4]) / 2.0
        sc = replace(basic_link_inputs.scenario, required_value=6.0 + threshold)
        inputs = replace(basic_link_inputs, scenario=sc)

        out = SimpleWorldSim().run(
            inputs, traj, OpsPolicy(min_elevation_deg=10.0, max_scan_deg=90.0), self.ENV
        )
        s = out.summary
        assert s["visibility"] == pytest.approx(0.8)
        assert s["link_availability"] == pytest.approx(0.5)
        assert s["availability"] == pytest.approx(0.4)
        assert s["not_visible_seconds"] == pytest.approx(2.0)
        assert s["link_outage_seconds"] == pytest.approx(4.0)
        assert s["outage_seconds"] == pytest.approx(6.0)
        assert out.visible_mask is not None
        assert list(out.visible_mask) == [False, False] + [True] * 8
        # Margins are reported for every visible step, failing or not.
        assert np.all(np.isfinite(out.margin_db[2:]))

    def test_scan_limit_bounds_a_nadir_pointing_satellite(
        self, basic_link_inputs: LinkInputs
    ) -> None:
        from dataclasses import replace

        from opensatcom.core.models import AntennaPointing
        from opensatcom.link.geometry import off_nadir_deg

        elev = np.array([12.0, 20.0, 45.0, 90.0])
        traj = _geometric_pass(elev)
        eta = [off_nadir_deg(e, r, 50.0) for e, r in zip(elev, traj.pass_data.range_m)]
        ops = OpsPolicy(min_elevation_deg=10.0, max_scan_deg=60.0)

        nadir = SimpleWorldSim().run(basic_link_inputs, traj, ops, self.ENV)
        assert out_visible(nadir) == [x <= 60.0 for x in eta]
        assert not all(out_visible(nadir))

        tracking = replace(basic_link_inputs, tx_pointing=AntennaPointing("track"))
        out = SimpleWorldSim().run(tracking, traj, ops, self.ENV)
        assert all(out_visible(out))


def out_visible(out: object) -> list[bool]:
    mask = out.visible_mask  # type: ignore[attr-defined]
    return [bool(v) for v in mask]
