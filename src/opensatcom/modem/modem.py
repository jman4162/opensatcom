"""Modem model composing ModCod list, performance curves, and ACM policy."""

from __future__ import annotations

import math

from opensatcom.core.models import ModCod
from opensatcom.core.protocols import ACMPolicy, PerformanceCurve
from opensatcom.modem.acm import best_feasible_modcod, esn0_threshold_db


class ModemModel:
    """Modem that maps carrier-to-noise density to ModCod and throughput.

    The symbol rate is ``Rs = B / (1 + rolloff)``, so ``Es/N0 = C/N0 -
    10 log10(Rs)``. The selected ModCod carries ``Rs * bits_per_symbol *
    code_rate * (1 - pilot_overhead)`` information bits per second, and the
    throughput is that rate times ``1 - BLER``.

    Parameters
    ----------
    modcods : list of ModCod
        Available modulation and coding schemes. All must share one
        rolloff, because the rolloff fixes the symbol rate in the channel.
    curves : dict of str to PerformanceCurve
        BLER curves versus Eb/N0, keyed by ModCod name.
    target_bler : float
        Target block error rate threshold.
    acm_policy : ACMPolicy
        Stateful selection policy, used when a time stamp is given.

    Raises
    ------
    ValueError
        If ``modcods`` is empty, mixes rolloffs, or lacks a curve.
    """

    def __init__(
        self,
        modcods: list[ModCod],
        curves: dict[str, PerformanceCurve],
        target_bler: float,
        acm_policy: ACMPolicy,
    ) -> None:
        if not modcods:
            raise ValueError("ModemModel needs at least one ModCod")
        rolloffs = {mc.rolloff for mc in modcods}
        if len(rolloffs) > 1:
            raise ValueError(
                f"All ModCods must share one rolloff (got {sorted(rolloffs)}): the "
                "rolloff sets the symbol rate that fits in the bandwidth"
            )
        missing = [mc.name for mc in modcods if mc.name not in curves]
        if missing:
            raise ValueError(f"No performance curve for ModCod(s): {', '.join(missing)}")
        self.modcods = modcods
        self.curves = curves
        self.target_bler = target_bler
        self.acm_policy = acm_policy
        self.rolloff = modcods[0].rolloff
        self._by_name = {mc.name: mc for mc in modcods}
        self._thresholds = {
            mc.name: esn0_threshold_db(mc, curves[mc.name], target_bler) for mc in modcods
        }

    def symbol_rate_baud(self, bandwidth_hz: float) -> float:
        """Symbol rate that fits in ``bandwidth_hz`` with this rolloff.

        Parameters
        ----------
        bandwidth_hz : float
            Occupied bandwidth in Hz.

        Returns
        -------
        float
            Symbol rate in baud.
        """
        return bandwidth_hz / (1.0 + self.rolloff)

    def best_modcod(self, esn0_db: float) -> ModCod:
        """Most efficient supported ModCod, without hysteresis or state.

        Parameters
        ----------
        esn0_db : float
            Available Es/N0 in dB.

        Returns
        -------
        ModCod
            The selected ModCod; the most robust one when none is supported.
        """
        return best_feasible_modcod(self.modcods, self._thresholds, esn0_db)

    def evaluate(
        self,
        cn0_dbhz: float,
        bandwidth_hz: float,
        t_s: float | None = None,
    ) -> dict[str, float | str]:
        """Select a ModCod and compute rates for a carrier.

        Parameters
        ----------
        cn0_dbhz : float
            Carrier-to-noise density ratio in dB-Hz.
        bandwidth_hz : float
            Occupied bandwidth in Hz.
        t_s : float or None, optional
            Simulation time in seconds. When given, the stateful ACM policy
            selects the ModCod (hysteresis and hold time apply). When None,
            the most efficient supported ModCod is chosen and the policy's
            state is left untouched, so independent snapshots do not
            influence each other.

        Returns
        -------
        dict
            ``throughput_mbps``, ``selected_modcod``,
            ``spectral_eff_bps_per_hz`` (information rate over bandwidth),
            ``bler_est``, ``esn0_db``, ``ebn0_db`` (per information bit of
            the selected ModCod), ``info_rate_bps``, ``symbol_rate_baud``
            and ``esn0_margin_db`` (Es/N0 above the selected ModCod's
            threshold).
        """
        rs = self.symbol_rate_baud(bandwidth_hz)
        esn0_db = cn0_dbhz - 10.0 * math.log10(rs)
        if t_s is None:
            selected = self.best_modcod(esn0_db)
        else:
            selected = self.acm_policy.select_modcod(esn0_db, t_s)
        return self._rates(self._by_name.get(selected.name, selected), esn0_db, rs, bandwidth_hz)

    def _rates(
        self, mc: ModCod, esn0_db: float, rs: float, bandwidth_hz: float
    ) -> dict[str, float | str]:
        bits = mc.info_bits_per_symbol()
        info_rate_bps = rs * bits
        ebn0_db = esn0_db - 10.0 * math.log10(bits)
        bler_est = self.curves[mc.name].bler(ebn0_db - mc.impl_margin_db)
        throughput_bps = info_rate_bps * (1.0 - bler_est)
        threshold = self._thresholds.get(mc.name, math.nan)
        return {
            "throughput_mbps": throughput_bps / 1e6,
            "selected_modcod": mc.name,
            "spectral_eff_bps_per_hz": info_rate_bps / bandwidth_hz,
            "bler_est": bler_est,
            "esn0_db": esn0_db,
            "ebn0_db": ebn0_db,
            "info_rate_bps": info_rate_bps,
            "symbol_rate_baud": rs,
            "esn0_margin_db": esn0_db - threshold,
        }

    def throughput_mbps(
        self, ebn0_db: float, bandwidth_hz: float, t_s: float
    ) -> dict[str, float | str]:
        """Legacy entry point: select a ModCod from C/N and a time stamp.

        Kept for callers written against 0.7. The first argument is the
        Eb/N0 referenced to a bit rate equal to the bandwidth, which is
        C/N in dB (the engine's Eb/N0 when no modem is attached). New code
        should call :meth:`evaluate` with C/N0.

        Parameters
        ----------
        ebn0_db : float
            C/N in dB (C/N0 minus 10 log10 of the bandwidth).
        bandwidth_hz : float
            Occupied bandwidth in Hz.
        t_s : float
            Simulation time in seconds, passed to the ACM policy.

        Returns
        -------
        dict
            As :meth:`evaluate`.
        """
        cn0_dbhz = ebn0_db + 10.0 * math.log10(bandwidth_hz)
        return self.evaluate(cn0_dbhz, bandwidth_hz, t_s)

    def reset(self) -> None:
        """Reset the ACM policy's state, when it has any.

        Returns
        -------
        None
        """
        reset = getattr(self.acm_policy, "reset", None)
        if callable(reset):
            reset()
