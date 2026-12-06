"""Adaptive Coding and Modulation policy with hysteresis."""

from __future__ import annotations

import math

from opensatcom.core.models import ModCod
from opensatcom.core.protocols import PerformanceCurve


def esn0_threshold_db(modcod: ModCod, curve: PerformanceCurve, target_bler: float) -> float:
    """Es/N0 in dB a ModCod needs to reach ``target_bler``.

    Performance curves are functions of Eb/N0 per information bit, so the
    symbol-energy threshold is ``Eb/N0 + 10 log10(information bits per
    transmitted symbol)`` plus the ModCod's implementation margin.

    Parameters
    ----------
    modcod : ModCod
        The modulation and coding scheme.
    curve : PerformanceCurve
        Its BLER curve versus Eb/N0.
    target_bler : float
        Block error rate the threshold is defined at.

    Returns
    -------
    float
        Required Es/N0 in dB.
    """
    return (
        curve.required_ebn0_db(target_bler)
        + 10.0 * math.log10(modcod.info_bits_per_symbol())
        + modcod.impl_margin_db
    )


def best_feasible_modcod(
    modcods: list[ModCod],
    thresholds_db: dict[str, float],
    esn0_db: float,
    margin_db: float = 0.0,
) -> ModCod:
    """Most spectrally efficient ModCod whose threshold plus margin is met.

    Ties in efficiency go to the lower threshold. When no ModCod is
    supported, returns the one with the lowest threshold.

    Parameters
    ----------
    modcods : list of ModCod
        Candidates.
    thresholds_db : dict of str to float
        Required Es/N0 in dB keyed by ModCod name.
    esn0_db : float
        Available Es/N0 in dB.
    margin_db : float, optional
        Extra margin a candidate must clear (the hysteresis on an upstep).

    Returns
    -------
    ModCod
        The selected ModCod.
    """
    feasible = [mc for mc in modcods if esn0_db >= thresholds_db[mc.name] + margin_db]
    if not feasible:
        return min(modcods, key=lambda mc: thresholds_db[mc.name])
    return max(
        feasible,
        key=lambda mc: (mc.net_spectral_eff_bps_per_hz(), -thresholds_db[mc.name]),
    )


class HysteresisACMPolicy:
    """ACM policy with hysteresis to prevent ModCod flapping.

    Decisions are made on Es/N0 (energy per transmitted symbol), the
    quantity a DVB-S2 receiver measures and the one ETSI EN 302 307-1
    tabulates. Each ModCod's threshold is derived from its Eb/N0 curve at
    ``target_bler`` (see :func:`esn0_threshold_db`).

    - The first call selects the most efficient supported ModCod.
    - When Es/N0 falls below the current ModCod's threshold the policy
      steps down at once to the most efficient supported ModCod.
    - It steps up only after ``hold_time_s`` has passed since the last
      switch, and then straight to the most efficient ModCod whose
      threshold plus ``hysteresis_db`` is met.

    Call :meth:`reset` before replaying a new time series.

    Parameters
    ----------
    modcods : list[ModCod]
        Available ModCod configurations to select from.
    curves : dict[str, PerformanceCurve]
        Mapping of ModCod name to its BLER curve versus Eb/N0.
    target_bler : float
        Target block error rate used to compute the thresholds.
    hysteresis_db : float, optional
        Additional Es/N0 margin (in dB) required to step up. Default 0.5.
    hold_time_s : float, optional
        Minimum time (in seconds) after the last switch before an upstep
        is permitted. Default 2.0.
    """

    def __init__(
        self,
        modcods: list[ModCod],
        curves: dict[str, PerformanceCurve],
        target_bler: float,
        hysteresis_db: float = 0.5,
        hold_time_s: float = 2.0,
    ) -> None:
        if not modcods:
            raise ValueError("HysteresisACMPolicy needs at least one ModCod")
        missing = [mc.name for mc in modcods if mc.name not in curves]
        if missing:
            raise ValueError(f"No performance curve for ModCod(s): {', '.join(missing)}")
        self._thresholds = {
            mc.name: esn0_threshold_db(mc, curves[mc.name], target_bler) for mc in modcods
        }
        self._modcods = sorted(modcods, key=lambda mc: self._thresholds[mc.name])
        self._curves = curves
        self._target_bler = target_bler
        self._hysteresis_db = hysteresis_db
        self._hold_time_s = hold_time_s
        self._current: ModCod | None = None
        self._last_switch_t_s = -math.inf

    @property
    def hysteresis_db(self) -> float:
        """Extra Es/N0 margin (dB) required to step up."""
        return self._hysteresis_db

    @property
    def hold_time_s(self) -> float:
        """Minimum time (s) after the last switch before an upstep."""
        return self._hold_time_s

    @property
    def esn0_thresholds_db(self) -> dict[str, float]:
        """Required Es/N0 (dB) per ModCod name at the target BLER."""
        return dict(self._thresholds)

    def best_modcod(self, esn0_db: float) -> ModCod:
        """Most efficient supported ModCod, ignoring hysteresis and state.

        Parameters
        ----------
        esn0_db : float
            Available Es/N0 in dB.

        Returns
        -------
        ModCod
            The selected ModCod; the most robust one when none is supported.
        """
        return best_feasible_modcod(self._modcods, self._thresholds, esn0_db)

    def select_modcod(self, esn0_db: float, t_s: float) -> ModCod:
        """Select a ModCod for the current Es/N0 and time.

        Parameters
        ----------
        esn0_db : float
            Current Es/N0 in dB.
        t_s : float
            Current simulation time in seconds.

        Returns
        -------
        ModCod
            The selected ModCod for the current link conditions.
        """
        current = self._current
        if current is None:
            self._switch(self.best_modcod(esn0_db), t_s)
        elif esn0_db < self._thresholds[current.name]:
            candidate = self.best_modcod(esn0_db)
            if candidate.name != current.name:
                self._switch(candidate, t_s)
        elif t_s - self._last_switch_t_s >= self._hold_time_s:
            candidate = best_feasible_modcod(
                self._modcods, self._thresholds, esn0_db, self._hysteresis_db
            )
            if candidate.net_spectral_eff_bps_per_hz() > current.net_spectral_eff_bps_per_hz():
                self._switch(candidate, t_s)
        assert self._current is not None
        return self._current

    def _switch(self, modcod: ModCod, t_s: float) -> None:
        self._current = modcod
        self._last_switch_t_s = t_s

    def reset(self) -> None:
        """Forget the current ModCod and the last switch time.

        Returns
        -------
        None
        """
        self._current = None
        self._last_switch_t_s = -math.inf
