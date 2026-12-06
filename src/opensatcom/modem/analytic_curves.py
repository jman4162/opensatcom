"""Analytic BLER waterfall curves for LDPC-coded modulation."""

from __future__ import annotations

import math


def _erfcinv(y: float) -> float:
    """Inverse complementary error function for ``0 < y < 2``.

    Bisection on :func:`math.erfc`, which is accurate to double precision
    in the deep tail (unlike the Abramowitz and Stegun 7.1.26 polynomial,
    whose absolute error of 1.5e-7 swamps block error rates near 1e-7).
    """
    if not 0.0 < y < 2.0:
        raise ValueError(f"erfcinv argument must lie in (0, 2), got {y}")
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if math.erfc(mid) > y:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-15:
            break
    return 0.5 * (lo + hi)


class AnalyticBERCurve:
    """Analytic BLER waterfall for an LDPC-coded ModCod.

    The curve is ``BLER(Eb/N0) = 0.5 erfc(k (Eb/N0 - x0))`` in dB, with
    ``x0`` placed so that ``BLER(required_ebn0_ref_db) = reference_bler``
    exactly and ``k`` set by the waterfall width: the Eb/N0 span between
    BLER 1e-1 and 1e-7. DVB-S2 normal frames (64 800 bits) fall that far
    in a few tenths of a dB, hence the 0.4 dB default.

    This is a shape model anchored at one published point, not a decoder
    simulation. Supply a :class:`~opensatcom.modem.curves.TablePerformanceCurve`
    when measured PER curves are available.

    Parameters
    ----------
    bits_per_symbol : float
        Bits per modulation symbol (2 = QPSK, 3 = 8PSK, 4 = 16APSK,
        5 = 32APSK).
    code_rate : float
        FEC code rate (e.g., 0.5, 0.75).
    required_ebn0_ref_db : float
        Eb/N0 in dB at which the block error rate equals ``reference_bler``.
    reference_bler : float, optional
        Block error rate at the anchor point (default 1e-7, the packet
        error rate of ETSI EN 302 307-1 Table 13).
    waterfall_width_db : float, optional
        Eb/N0 span in dB between BLER 1e-1 and 1e-7 (default 0.4).
    """

    def __init__(
        self,
        bits_per_symbol: float,
        code_rate: float,
        required_ebn0_ref_db: float,
        reference_bler: float = 1e-7,
        waterfall_width_db: float = 0.4,
    ) -> None:
        if not 0.0 < reference_bler < 1.0:
            raise ValueError(f"reference_bler must lie in (0, 1), got {reference_bler}")
        if waterfall_width_db <= 0.0:
            raise ValueError(f"waterfall_width_db must be positive, got {waterfall_width_db}")
        self.bits_per_symbol = bits_per_symbol
        self.code_rate = code_rate
        self.required_ebn0_ref_db = required_ebn0_ref_db
        self.reference_bler = reference_bler
        self.waterfall_width_db = waterfall_width_db
        self._k = (_erfcinv(2e-7) - _erfcinv(2e-1)) / waterfall_width_db
        self._x0 = required_ebn0_ref_db - _erfcinv(2.0 * reference_bler) / self._k

    def bler(self, ebn0_db: float) -> float:
        """Block error rate at the given Eb/N0.

        Parameters
        ----------
        ebn0_db : float
            Energy per information bit to noise density ratio in dB.

        Returns
        -------
        float
            Block error rate in [0, 1].
        """
        value = 0.5 * math.erfc(self._k * (ebn0_db - self._x0))
        return max(min(value, 1.0), 0.0)

    def required_ebn0_db(self, target_bler: float) -> float:
        """Eb/N0 in dB at which the block error rate equals ``target_bler``.

        Parameters
        ----------
        target_bler : float
            Desired block error rate, in (0, 1).

        Returns
        -------
        float
            Required Eb/N0 in dB.

        Raises
        ------
        ValueError
            If ``target_bler`` is not in (0, 1).
        """
        if not 0.0 < target_bler < 1.0:
            raise ValueError(f"target_bler must lie in (0, 1), got {target_bler}")
        return self._x0 + _erfcinv(2.0 * target_bler) / self._k
