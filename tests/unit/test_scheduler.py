"""Tests for resource schedulers."""

import pytest

from opensatcom.world.scheduler import ProportionalFairScheduler, RoundRobinScheduler
from opensatcom.world.traffic import TrafficDemand


class TestProportionalFairScheduler:
    def test_equal_priority_splits_equally_up_to_demand(self) -> None:
        """Proportional fairness on one shared link: max-min water-filling."""
        users = [
            TrafficDemand(user_id="u1", demand_mbps=10.0),
            TrafficDemand(user_id="u2", demand_mbps=30.0),
        ]
        sched = ProportionalFairScheduler()
        alloc = sched.allocate(users, capacity_mbps=16.0)
        assert alloc == pytest.approx({"u1": 8.0, "u2": 8.0})

    def test_is_work_conserving(self) -> None:
        """Capacity a small user does not need goes to the others."""
        users = [
            TrafficDemand(user_id="u1", demand_mbps=5.0),
            TrafficDemand(user_id="u2", demand_mbps=100.0),
            TrafficDemand(user_id="u3", demand_mbps=100.0),
        ]
        alloc = ProportionalFairScheduler().allocate(users, capacity_mbps=50.0)
        assert alloc == pytest.approx({"u1": 5.0, "u2": 22.5, "u3": 22.5})
        assert sum(alloc.values()) == pytest.approx(50.0)

    def test_priority_weights_the_share(self) -> None:
        users = [
            TrafficDemand(user_id="lo", demand_mbps=100.0, priority=0),
            TrafficDemand(user_id="hi", demand_mbps=100.0, priority=1),
        ]
        alloc = ProportionalFairScheduler().allocate(users, capacity_mbps=30.0)
        # Weights (priority + 1): 1 and 2.
        assert alloc == pytest.approx({"lo": 10.0, "hi": 20.0})

    def test_maximises_weighted_log_utility(self) -> None:
        """KKT conditions of max sum w log x, x <= d, sum x <= C, on random cases."""
        import numpy as np

        rng = np.random.default_rng(1)
        sched = ProportionalFairScheduler()
        for _ in range(200):
            n = int(rng.integers(1, 6))
            users = [
                TrafficDemand(
                    user_id=f"u{i}",
                    demand_mbps=float(rng.uniform(0.1, 50.0)),
                    priority=int(rng.integers(0, 3)),
                )
                for i in range(n)
            ]
            cap = float(rng.uniform(1.0, 120.0))
            alloc = sched.allocate(users, cap)
            total_demand = sum(u.demand_mbps for u in users)
            assert sum(alloc.values()) == pytest.approx(min(cap, total_demand), rel=1e-9)
            levels = []
            for u in users:
                x = alloc[u.user_id]
                assert -1e-12 <= x <= u.demand_mbps + 1e-9
                if x < u.demand_mbps - 1e-9:
                    levels.append(x / (u.priority + 1))
            # Every user below its demand sits at one common level, and no
            # capped user has a demand above that level.
            if levels:
                assert max(levels) - min(levels) < 1e-9
                for u in users:
                    if alloc[u.user_id] >= u.demand_mbps - 1e-9:
                        assert u.demand_mbps / (u.priority + 1) <= max(levels) + 1e-9

    def test_total_never_exceeds_capacity(self) -> None:
        users = [
            TrafficDemand(user_id="u1", demand_mbps=100.0),
            TrafficDemand(user_id="u2", demand_mbps=100.0),
        ]
        sched = ProportionalFairScheduler()
        alloc = sched.allocate(users, capacity_mbps=50.0)
        assert sum(alloc.values()) <= 50.0 + 1e-6

    def test_full_capacity_when_demand_low(self) -> None:
        users = [
            TrafficDemand(user_id="u1", demand_mbps=5.0),
            TrafficDemand(user_id="u2", demand_mbps=5.0),
        ]
        sched = ProportionalFairScheduler()
        alloc = sched.allocate(users, capacity_mbps=100.0)
        assert alloc["u1"] == pytest.approx(5.0)
        assert alloc["u2"] == pytest.approx(5.0)

    def test_empty_users(self) -> None:
        sched = ProportionalFairScheduler()
        alloc = sched.allocate([], capacity_mbps=100.0)
        assert alloc == {}


class TestRoundRobinScheduler:
    def test_splits_evenly(self) -> None:
        users = [
            TrafficDemand(user_id="u1", demand_mbps=100.0),
            TrafficDemand(user_id="u2", demand_mbps=100.0),
        ]
        sched = RoundRobinScheduler()
        alloc = sched.allocate(users, capacity_mbps=50.0)
        assert alloc["u1"] == pytest.approx(25.0)
        assert alloc["u2"] == pytest.approx(25.0)

    def test_caps_at_demand(self) -> None:
        users = [
            TrafficDemand(user_id="u1", demand_mbps=5.0),
            TrafficDemand(user_id="u2", demand_mbps=100.0),
        ]
        sched = RoundRobinScheduler()
        alloc = sched.allocate(users, capacity_mbps=100.0)
        assert alloc["u1"] == pytest.approx(5.0)  # Capped at demand

    def test_total_never_exceeds_capacity(self) -> None:
        users = [
            TrafficDemand(user_id=f"u{i}", demand_mbps=100.0)
            for i in range(10)
        ]
        sched = RoundRobinScheduler()
        alloc = sched.allocate(users, capacity_mbps=50.0)
        assert sum(alloc.values()) <= 50.0 + 1e-6
