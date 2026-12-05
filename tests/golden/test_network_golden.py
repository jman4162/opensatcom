"""Golden test vectors for network simulation."""

import pytest

from opensatcom.world.scheduler import ProportionalFairScheduler
from opensatcom.world.traffic import TrafficDemand


@pytest.mark.golden
class TestNetworkGolden:
    def test_proportional_fair_2_users(self) -> None:
        """Weighted proportional fairness with demand caps, worked by hand.

        Maximise w1 log x1 + w2 log x2 subject to x1 + x2 <= C, xi <= di.
        Without caps the optimum is xi = C wi / (w1 + w2); u2's priority 1
        doubles its weight: x = (10, 20) for C = 30. Raise C to 45 and u1
        hits its 12 Mbps demand; the remainder, 33, goes to u2.
        """
        users = [
            TrafficDemand(user_id="u1", demand_mbps=12.0, priority=0),
            TrafficDemand(user_id="u2", demand_mbps=40.0, priority=1),
        ]
        sched = ProportionalFairScheduler()
        assert sched.allocate(users, capacity_mbps=30.0) == pytest.approx({"u1": 10.0, "u2": 20.0})
        assert sched.allocate(users, capacity_mbps=45.0) == pytest.approx({"u1": 12.0, "u2": 33.0})
        assert sched.allocate(users, capacity_mbps=60.0) == pytest.approx({"u1": 12.0, "u2": 40.0})
