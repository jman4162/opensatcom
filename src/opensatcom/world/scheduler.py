"""Resource schedulers for network-level simulation."""

from __future__ import annotations

from opensatcom.world.traffic import TrafficDemand


class ProportionalFairScheduler:
    """Weighted proportional-fair allocation of one shared link.

    Solves ``max sum_i w_i log x_i`` subject to ``sum_i x_i <= C`` and
    ``0 <= x_i <= d_i`` (capacity ``C``, demand ``d_i``). All users share
    one link here, so the optimum is weighted water-filling:
    ``x_i = min(d_i, lambda * w_i)`` with ``lambda`` set so the capacity is
    used up, or every demand met. The allocation is work-conserving: what
    a user does not need goes to the others.

    Parameters
    ----------
    alpha : float
        Exponent on the priority weight, ``w_i = (priority_i + 1) ** alpha``.
        ``alpha = 0`` ignores priorities (max-min fair split).
    """

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha

    def allocate(self, users: list[TrafficDemand], capacity_mbps: float) -> dict[str, float]:
        """Allocate capacity across users.

        Parameters
        ----------
        users : list[TrafficDemand]
            User demands; ``priority`` must be at least 0.
        capacity_mbps : float
            Link capacity in Mbps.

        Returns
        -------
        dict[str, float]
            Mbps per user ID. The total is ``min(capacity, total demand)``.
        """
        allocation = {u.user_id: 0.0 for u in users}
        if not users or capacity_mbps <= 0:
            return allocation

        weights: dict[str, float] = {}
        for u in users:
            if u.priority < 0:
                raise ValueError(f"user {u.user_id!r}: priority must be >= 0, got {u.priority}")
            weights[u.user_id] = float((u.priority + 1) ** self.alpha)

        # Cap users in increasing order of demand per unit weight; the rest
        # share what is left at a common level.
        pending = sorted(
            (u for u in users if u.demand_mbps > 0),
            key=lambda u: u.demand_mbps / weights[u.user_id],
        )
        remaining = capacity_mbps
        while pending:
            level = remaining / sum(weights[u.user_id] for u in pending)
            first = pending[0]
            if first.demand_mbps <= level * weights[first.user_id]:
                allocation[first.user_id] = first.demand_mbps
                remaining -= first.demand_mbps
                pending.pop(0)
                continue
            for u in pending:
                allocation[u.user_id] = level * weights[u.user_id]
            break
        return allocation


class RoundRobinScheduler:
    """Simple round-robin scheduler: equal share to each user.

    Each user gets capacity / n_users, capped at their demand.
    Remaining capacity from users whose demand is below their equal
    share is not redistributed.
    """

    def allocate(self, users: list[TrafficDemand], capacity_mbps: float) -> dict[str, float]:
        """Allocate capacity equally across users.

        Parameters
        ----------
        users : list[TrafficDemand]
            List of user traffic demands to schedule.
        capacity_mbps : float
            Total available capacity in Mbps.

        Returns
        -------
        dict[str, float]
            Mapping of user_id to allocated throughput in Mbps.
        """
        if not users or capacity_mbps <= 0:
            return {u.user_id: 0.0 for u in users}

        equal_share = capacity_mbps / len(users)
        return {u.user_id: min(equal_share, max(u.demand_mbps, 0.0)) for u in users}
