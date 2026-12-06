"""Tests for network-level world simulation."""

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
from opensatcom.propagation.fspl import FreeSpacePropagation
from opensatcom.world.network_sim import NetworkWorldSim
from opensatcom.world.providers import PrecomputedTrajectory, StaticEnvironmentProvider
from opensatcom.world.traffic import ConstantTrafficProfile, TrafficDemand


def _make_link_inputs() -> LinkInputs:
    return LinkInputs(
        tx_terminal=Terminal("sat", 0.0, 0.0, 35786e3),
        rx_terminal=Terminal("ground", 0.0, 0.0, 0.0, system_noise_temp_k=290.0),
        scenario=Scenario(
            name="test",
            direction="downlink",
            freq_hz=12e9,
            bandwidth_hz=36e6,
            polarization="RHCP",
            required_metric="ebn0_db",
            required_value=1.0,
        ),
        tx_antenna=ParametricAntenna(gain_dbi=40.0),
        rx_antenna=ParametricAntenna(gain_dbi=40.0),
        propagation=FreeSpacePropagation(),
        rf_chain=RFChainModel(tx_power_w=200.0, tx_losses_db=0.0, rx_noise_temp_k=0.0),
    )


def _make_trajectory(n_steps: int = 20) -> PrecomputedTrajectory:
    from opensatcom.geometry.slant import slant_range_m

    times = np.linspace(0, 300, n_steps)
    elev = np.linspace(30.0, 60.0, n_steps)
    az = np.zeros(n_steps)
    range_arr = np.array([slant_range_m(0.0, 35786e3, e) for e in elev])
    return PrecomputedTrajectory.from_arrays(times, elev, az, range_arr)


class TestNetworkWorldSim:
    def test_single_user_full_capacity(self) -> None:
        link_inputs = _make_link_inputs()
        traj = _make_trajectory(20)
        traffic = ConstantTrafficProfile([
            TrafficDemand(user_id="u1", demand_mbps=1.0),
        ])
        sim = NetworkWorldSim(scheduler="proportional_fair")
        out = sim.run(
            link_inputs,
            {"sat1": traj},
            OpsPolicy(min_elevation_deg=5.0),
            StaticEnvironmentProvider(PropagationConditions()),
            traffic,
        )
        assert "u1" in out.per_user_throughput_mbps
        # Single user should get up to their demand or capacity
        assert out.total_capacity_mbps.shape == (20,)

    def test_two_user_proportional_split(self) -> None:
        link_inputs = _make_link_inputs()
        traj = _make_trajectory(10)
        traffic = ConstantTrafficProfile([
            TrafficDemand(user_id="u1", demand_mbps=100.0),
            TrafficDemand(user_id="u2", demand_mbps=100.0),
        ])
        sim = NetworkWorldSim(scheduler="proportional_fair")
        out = sim.run(
            link_inputs,
            {"sat1": traj},
            OpsPolicy(min_elevation_deg=5.0),
            StaticEnvironmentProvider(PropagationConditions()),
            traffic,
        )
        # Both users should get similar throughput (equal demand)
        u1_mean = float(np.mean(out.per_user_throughput_mbps["u1"]))
        u2_mean = float(np.mean(out.per_user_throughput_mbps["u2"]))
        # With equal demand, allocation should be roughly equal
        if u1_mean > 0 and u2_mean > 0:
            ratio = u1_mean / u2_mean
            assert 0.5 < ratio < 2.0

    def test_satisfaction_metric(self) -> None:
        link_inputs = _make_link_inputs()
        traj = _make_trajectory(10)
        traffic = ConstantTrafficProfile([
            TrafficDemand(user_id="u1", demand_mbps=0.001),  # Very small demand
        ])
        sim = NetworkWorldSim()
        out = sim.run(
            link_inputs,
            {"sat1": traj},
            OpsPolicy(min_elevation_deg=5.0),
            StaticEnvironmentProvider(PropagationConditions()),
            traffic,
        )
        # Tiny demand should be fully satisfied
        assert out.user_satisfaction["u1"] >= 0.99


class TestShannonCapacity:
    def _run(self, link_inputs: LinkInputs, n: int = 6):  # type: ignore[no-untyped-def]
        traj = _make_trajectory(n)
        out = NetworkWorldSim().run(
            link_inputs,
            {"sat1": traj},
            OpsPolicy(min_elevation_deg=5.0),
            StaticEnvironmentProvider(PropagationConditions()),
            ConstantTrafficProfile([TrafficDemand(user_id="u1", demand_mbps=1e6)]),
        )
        return traj, out

    def test_capacity_is_shannon_on_c_over_n(self) -> None:
        import math
        from dataclasses import replace

        from opensatcom.link.engine import DefaultLinkEngine

        # A bit rate below the bandwidth makes Eb/N0 differ from C/N.
        li = _make_link_inputs()
        li = replace(li, scenario=replace(li.scenario, data_rate_bps=5e6))
        traj, out = self._run(li)
        bw = li.scenario.bandwidth_hz
        pd = traj.pass_data
        for i in range(len(pd.times_s)):
            snap = DefaultLinkEngine().evaluate_snapshot(
                float(pd.elev_deg[i]),
                float(pd.az_deg[i]),
                float(pd.range_m[i]),
                li,
                PropagationConditions(),
            )
            cn = 10.0 ** ((snap.cn0_dbhz - 10.0 * math.log10(bw)) / 10.0)
            assert out.total_capacity_mbps[i] == pytest.approx(bw * math.log2(1.0 + cn) / 1e6)

    def test_capacity_does_not_depend_on_the_requirement_metric(self) -> None:
        from dataclasses import replace

        li = _make_link_inputs()
        cn0 = replace(li, scenario=replace(li.scenario, required_metric="cn0_dbhz",
                                           required_value=60.0))
        _, a = self._run(li)
        _, b = self._run(cn0)
        np.testing.assert_allclose(a.total_capacity_mbps, b.total_capacity_mbps, rtol=1e-12)

    def test_failed_requirement_still_has_capacity(self) -> None:
        from dataclasses import replace

        li = _make_link_inputs()
        strict = replace(li, scenario=replace(li.scenario, required_value=200.0))
        _, out = self._run(strict)
        assert out.base.base.outages_mask.all()
        assert (out.total_capacity_mbps > 0).all()

    def test_user_joining_later_is_tracked(self) -> None:
        class LateJoiner:
            def demands_at(self, t_s: float) -> list[TrafficDemand]:
                users = [TrafficDemand(user_id="early", demand_mbps=1.0)]
                if t_s > 100.0:
                    users.append(TrafficDemand(user_id="late", demand_mbps=1.0))
                return users

        out = NetworkWorldSim().run(
            _make_link_inputs(),
            {"sat1": _make_trajectory(6)},
            OpsPolicy(min_elevation_deg=5.0),
            StaticEnvironmentProvider(PropagationConditions()),
            LateJoiner(),  # type: ignore[arg-type]
        )
        late = out.per_user_throughput_mbps["late"]
        assert late[0] == 0.0 and late[-1] == pytest.approx(1.0)
        assert out.user_satisfaction["late"] == pytest.approx(1.0)
