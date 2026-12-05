"""Simple world simulation engine (Tier 1: single sat ↔ terminal)."""

from __future__ import annotations

import numpy as np

from opensatcom.core.models import (
    LinkInputs,
    OpsPolicy,
    WorldSimOutputs,
)
from opensatcom.link.engine import DefaultLinkEngine
from opensatcom.link.geometry import antenna_angles
from opensatcom.world.providers import PrecomputedTrajectory, StaticEnvironmentProvider


def link_visible(
    inputs: LinkInputs, elev_deg: float, az_deg: float, range_m: float, ops: OpsPolicy
) -> bool:
    """Whether the operational policy lets the link be used at this geometry.

    The satellite must be at or above ``ops.min_elevation_deg`` and each
    antenna must see the other terminal within ``ops.max_scan_deg`` of its
    boresight.

    Parameters
    ----------
    inputs : LinkInputs
        Link configuration (pointing decides each antenna's off-boresight
        angle).
    elev_deg, az_deg : float
        Elevation and azimuth of the space terminal seen from the ground.
    range_m : float
        Slant range in metres.
    ops : OpsPolicy
        Elevation mask and scan limit.

    Returns
    -------
    bool
        True when the step is inside coverage.
    """
    if elev_deg < ops.min_elevation_deg:
        return False
    for end in ("tx", "rx"):
        theta, _ = antenna_angles(inputs, end, elev_deg, az_deg, range_m)
        if theta > ops.max_scan_deg:
            return False
    return True


def summarize_service(
    times_s: np.ndarray,
    visible: np.ndarray,
    outages: np.ndarray,
    margin_db: np.ndarray,
    throughput_mbps: np.ndarray,
) -> dict[str, float]:
    """Summary statistics that keep visibility and link outage apart.

    Parameters
    ----------
    times_s : numpy.ndarray
        Time stamps (uniform step).
    visible : numpy.ndarray of bool
        Steps inside coverage (see :func:`link_visible`).
    outages : numpy.ndarray of bool
        Steps without service: not visible, or negative margin.
    margin_db : numpy.ndarray
        Margin per step (NaN where not visible).
    throughput_mbps : numpy.ndarray
        Throughput per step (0 where not visible).

    Returns
    -------
    dict
        ``visibility`` (fraction of steps visible), ``link_availability``
        (fraction of visible steps with non-negative margin),
        ``availability`` (fraction of all steps with service, the product
        of the two), ``outage_seconds`` (no service) split into
        ``not_visible_seconds`` and ``link_outage_seconds``, margin
        statistics over the visible steps (negative margins included) and
        the mean throughput over the visible steps.
    """
    n_steps = len(times_s)
    dt_s = float(times_s[1] - times_s[0]) if n_steps > 1 else 1.0
    n_visible = int(np.sum(visible))
    n_service = int(np.sum(~outages))
    visible_margins = margin_db[visible]

    def stat(fn: object, *args: float) -> float:
        if n_visible == 0:
            return float("nan")
        return float(fn(visible_margins, *args))  # type: ignore[operator]

    return {
        "visibility": n_visible / n_steps if n_steps else 0.0,
        "link_availability": n_service / n_visible if n_visible else 0.0,
        "availability": n_service / n_steps if n_steps else 0.0,
        "outage_seconds": float(np.sum(outages)) * dt_s,
        "not_visible_seconds": float(np.sum(~visible)) * dt_s,
        "link_outage_seconds": float(np.sum(visible & outages)) * dt_s,
        "margin_db_min": stat(np.min),
        "margin_db_mean": stat(np.mean),
        "margin_db_p05": stat(np.percentile, 5),
        "margin_db_p50": stat(np.percentile, 50),
        "margin_db_p95": stat(np.percentile, 95),
        "throughput_mbps_mean": (float(np.mean(throughput_mbps[visible])) if n_visible else 0.0),
    }


class SimpleWorldSim:
    """Tier 1 world simulation: single satellite to terminal time-series.

    Evaluates a snapshot link budget at each time step along a pre-computed
    satellite pass. Steps outside coverage (below the elevation mask or
    beyond an antenna's scan limit) are not evaluated; visible steps with a
    negative margin are link outages. The summary keeps the two apart.

    The propagation fades are the ones exceeded for the configured
    fraction of an average year (``availability_target``), applied at
    every step. ``link_availability`` is therefore the fraction of
    visible time on which the link closes *at that fade*, not an annual
    availability statistic; where the margin stays non-negative the link
    meets the target.

    Examples
    --------
    >>> sim = SimpleWorldSim()
    >>> result = sim.run(link_inputs, trajectory, OpsPolicy(), env)
    >>> result.summary["visibility"], result.summary["link_availability"]
    (0.9, 1.0)
    """

    def __init__(self) -> None:
        self._engine = DefaultLinkEngine()

    def run(
        self,
        link_inputs: LinkInputs,
        trajectory: PrecomputedTrajectory,
        ops: OpsPolicy,
        env: StaticEnvironmentProvider,
        doppler_hz: np.ndarray | None = None,
    ) -> WorldSimOutputs:
        """Run the Tier 1 simulation over a satellite pass.

        Parameters
        ----------
        link_inputs : LinkInputs
            Link configuration (terminals, antennas, propagation, RF chain).
        trajectory : PrecomputedTrajectory
            Pre-computed satellite trajectory with elevation, azimuth,
            and range arrays.
        ops : OpsPolicy
            Operational constraints (elevation mask, scan limit).
        env : StaticEnvironmentProvider
            Environment provider for propagation conditions at each step.
        doppler_hz : numpy.ndarray or None
            Pre-computed Doppler shift time series in Hz. If provided,
            included in the output.

        Returns
        -------
        WorldSimOutputs
            Time-series results with margin, throughput, outage and
            visibility masks, and summary statistics from
            :func:`summarize_service`.
        """
        pd = trajectory.pass_data
        n_steps = len(pd.times_s)

        margins = np.full(n_steps, float("nan"))
        throughputs = np.zeros(n_steps)
        visible = np.zeros(n_steps, dtype=bool)
        outages = np.ones(n_steps, dtype=bool)
        modcod_names: list[str] = []
        breakdown_ts: dict[str, np.ndarray] = {}

        # Each run replays its own time series: start the ACM afresh.
        if link_inputs.modem is not None and hasattr(link_inputs.modem, "reset"):
            link_inputs.modem.reset()

        for i in range(n_steps):
            elev = float(pd.elev_deg[i])
            az = float(pd.az_deg[i])
            rng = float(pd.range_m[i])
            t = float(pd.times_s[i])

            if not link_visible(link_inputs, elev, az, rng, ops):
                modcod_names.append("")
                continue
            visible[i] = True

            cond = env.conditions(t, link_inputs.tx_terminal, link_inputs.rx_terminal)
            out = self._engine.evaluate_snapshot(elev, az, rng, link_inputs, cond, t_s=t)

            margins[i] = out.margin_db
            outages[i] = out.margin_db < 0
            # The modem's rate, even below the requirement: the link still
            # carries traffic at a reduced ModCod.
            if out.throughput_mbps is not None:
                throughputs[i] = out.throughput_mbps
            modcod_names.append(out.selected_modcod or "")

            if out.breakdown is not None:
                for key, val in out.breakdown.items():
                    if key not in breakdown_ts:
                        breakdown_ts[key] = np.full(n_steps, float("nan"))
                    breakdown_ts[key][i] = val

        summary = summarize_service(pd.times_s, visible, outages, margins, throughputs)

        return WorldSimOutputs(
            times_s=pd.times_s,
            elev_deg=pd.elev_deg,
            range_m=pd.range_m,
            margin_db=margins,
            throughput_mbps=throughputs if link_inputs.modem is not None else None,
            selected_modcod=modcod_names if link_inputs.modem is not None else None,
            outages_mask=outages,
            summary=summary,
            breakdown_timeseries=breakdown_ts if breakdown_ts else None,
            az_deg=pd.az_deg,
            doppler_hz=doppler_hz,
            visible_mask=visible,
        )
