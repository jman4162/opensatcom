"""Network-level world simulation (Tier 3) with traffic scheduling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from opensatcom.core.models import (
    LinkInputs,
    OpsPolicy,
)
from opensatcom.world.multisim import MultiSatWorldSim, MultiSatWorldSimOutputs
from opensatcom.world.providers import PrecomputedTrajectory, StaticEnvironmentProvider
from opensatcom.world.scheduler import ProportionalFairScheduler, RoundRobinScheduler
from opensatcom.world.traffic import TrafficProfile


@dataclass
class NetworkSimOutputs:
    """Outputs from network-level simulation, extends MultiSatWorldSimOutputs.

    Parameters
    ----------
    base : MultiSatWorldSimOutputs
        Underlying multi-satellite simulation outputs.
    per_user_throughput_mbps : dict[str, np.ndarray]
        Allocated throughput (Mbps) time-series per user ID.
    total_capacity_mbps : np.ndarray
        Total available link capacity (Mbps) at each timestep.
    user_satisfaction : dict[str, float]
        Fraction of total demand served over the simulation, per user ID
        (0.0 = none served, 1.0 = fully served).
    """

    base: MultiSatWorldSimOutputs
    per_user_throughput_mbps: dict[str, np.ndarray]
    total_capacity_mbps: np.ndarray
    user_satisfaction: dict[str, float]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NetworkSimOutputs):
            return NotImplemented
        return self.base == other.base

    def __hash__(self) -> int:
        return hash(self.base)


class NetworkWorldSim:
    """Tier 3 world simulation: multi-satellite with traffic scheduling.

    At each timestep:
    1. Evaluate link per satellite (via MultiSatWorldSim)
    2. Take the capacity from the modem, or the Shannon bound on C/N
    3. Schedule traffic across users based on demand and capacity
    4. Record per-user throughput and satisfaction metrics

    All users share the serving link's geometry and capacity: a per-user
    geometry is not modelled.

    Parameters
    ----------
    scheduler : str
        Scheduler type: "proportional_fair" (default) or "round_robin".
    """

    def __init__(self, scheduler: str = "proportional_fair") -> None:
        self._scheduler: ProportionalFairScheduler | RoundRobinScheduler
        if scheduler == "round_robin":
            self._scheduler = RoundRobinScheduler()
        else:
            self._scheduler = ProportionalFairScheduler()

    def run(
        self,
        link_inputs: LinkInputs,
        trajectories: dict[str, PrecomputedTrajectory],
        ops: OpsPolicy,
        env: StaticEnvironmentProvider,
        traffic_profile: TrafficProfile,
    ) -> NetworkSimOutputs:
        """Run network simulation with traffic scheduling.

        Parameters
        ----------
        link_inputs : LinkInputs
            Base link inputs (antenna, RF chain, scenario).
        trajectories : dict[str, PrecomputedTrajectory]
            Satellite trajectories keyed by satellite ID.
        ops : OpsPolicy
            Operational policy with min elevation and handover hysteresis.
        env : StaticEnvironmentProvider
            Environment conditions provider.
        traffic_profile : TrafficProfile
            Time-varying traffic demand profile for all users.

        Returns
        -------
        NetworkSimOutputs
            Network-level outputs including per-user throughput allocation
            and satisfaction metrics.
        """
        # First run the multi-sat sim to get link-level results
        multi_sim = MultiSatWorldSim()
        multi_out = multi_sim.run(link_inputs, trajectories, ops, env)

        base_out = multi_out.base
        n_steps = len(base_out.times_s)

        # Capacity at each step: the modem's rate when there is a modem,
        # else the Shannon bound B log2(1 + C/N) on the serving link. Only
        # steps outside coverage have none; a step that misses the user's
        # requirement still carries traffic.
        total_capacity = np.zeros(n_steps)
        bw_hz = link_inputs.scenario.bandwidth_hz
        visible = (
            base_out.visible_mask if base_out.visible_mask is not None else ~base_out.outages_mask
        )
        if base_out.throughput_mbps is not None:
            total_capacity = np.where(visible, base_out.throughput_mbps, 0.0)
        else:
            assert base_out.breakdown_timeseries is not None
            cn0_dbhz = base_out.breakdown_timeseries["cn0_dbhz"]
            cn_lin = 10.0 ** ((cn0_dbhz - 10.0 * np.log10(bw_hz)) / 10.0)
            shannon_mbps = bw_hz * np.log2(1.0 + cn_lin) / 1e6
            total_capacity = np.where(visible, np.nan_to_num(shannon_mbps), 0.0)

        # Schedule traffic at each timestep. Users are tracked from the first
        # step they appear in, so a user who joins late is still counted.
        per_user_throughput: dict[str, np.ndarray] = {}
        demand_total: dict[str, float] = {}
        served_total: dict[str, float] = {}
        for i in range(n_steps):
            demands = traffic_profile.demands_at(float(base_out.times_s[i]))
            allocation = self._scheduler.allocate(demands, float(total_capacity[i]))
            for d in demands:
                if d.user_id not in per_user_throughput:
                    per_user_throughput[d.user_id] = np.zeros(n_steps)
                    demand_total[d.user_id] = 0.0
                    served_total[d.user_id] = 0.0
                allocated = allocation.get(d.user_id, 0.0)
                per_user_throughput[d.user_id][i] = allocated
                demand_total[d.user_id] += d.demand_mbps
                served_total[d.user_id] += allocated

        # Satisfaction: fraction of the user's demand served over the run.
        user_satisfaction = {
            uid: served_total[uid] / demand_total[uid] if demand_total[uid] > 0 else 0.0
            for uid in per_user_throughput
        }

        return NetworkSimOutputs(
            base=multi_out,
            per_user_throughput_mbps=per_user_throughput,
            total_capacity_mbps=total_capacity,
            user_satisfaction=user_satisfaction,
        )
