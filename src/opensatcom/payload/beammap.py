"""BeamMap — grid of interference evaluation points for capacity mapping."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from opensatcom.payload.interference import InterferenceResult


@dataclass(frozen=True)
class BeamMapPoint:
    """A single evaluated point in the beam map grid.

    Parameters
    ----------
    az_deg : float
        Grid azimuth offset from nadir in degrees.
    el_deg : float
        Grid elevation offset from nadir in degrees.
    serving_beam_id : str
        Identifier of the beam serving this grid point.
    result : InterferenceResult
        Interference evaluation result at this point.
    """

    az_deg: float
    el_deg: float
    serving_beam_id: str
    result: InterferenceResult


class BeamMap:
    """Collection of evaluated beam map points with analysis methods.

    Parameters
    ----------
    points : list[BeamMapPoint]
        List of evaluated beam map points, each holding interference
        evaluation results for one grid location.
    """

    def __init__(self, points: list[BeamMapPoint]) -> None:
        self._points = list(points)

    @property
    def points(self) -> list[BeamMapPoint]:
        return list(self._points)

    def __len__(self) -> int:
        return len(self._points)

    def __iter__(self) -> Iterator[BeamMapPoint]:
        return iter(self._points)

    def to_dataframe(self) -> pd.DataFrame:
        """Export beam map to a DataFrame for analysis and persistence.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns: ``az_deg``, ``el_deg``,
            ``serving_beam_id``, ``ground_elev_deg``, ``range_m``,
            ``signal_dbw``, ``interference_dbw``, ``noise_dbw``,
            ``cnir_db``, ``sinr_db``, ``cn0_dbhz``, ``cn0i_dbhz``,
            ``ebn0_db``, ``margin_db``, ``throughput_mbps`` and
            ``selected_modcod``.
        """
        records = []
        for p in self._points:
            r = p.result
            records.append(
                {
                    "az_deg": p.az_deg,
                    "el_deg": p.el_deg,
                    "serving_beam_id": p.serving_beam_id,
                    "ground_elev_deg": r.ground_elev_deg,
                    "range_m": r.range_m,
                    "signal_dbw": r.signal_dbw,
                    "interference_dbw": r.interference_dbw,
                    "noise_dbw": r.noise_dbw,
                    "cnir_db": r.cnir_db,
                    "sinr_db": r.sinr_db,
                    "cn0_dbhz": r.cn0_dbhz,
                    "cn0i_dbhz": r.cn0i_dbhz,
                    "ebn0_db": r.ebn0_db,
                    "margin_db": r.margin_db,
                    "throughput_mbps": r.throughput_mbps,
                    "selected_modcod": r.selected_modcod,
                }
            )
        return pd.DataFrame(records)

    @property
    def sinr_db_mean(self) -> float:
        """Mean C/I across the points that see interference (NaN if none)."""
        vals = [p.result.sinr_db for p in self._points if np.isfinite(p.result.sinr_db)]
        return float(np.mean(vals)) if vals else math.nan

    @property
    def sinr_db_min(self) -> float:
        """Minimum C/I across the points (inf when no point sees interference)."""
        vals = [p.result.sinr_db for p in self._points]
        return float(np.min(vals)) if vals else math.nan

    @property
    def cnir_db_mean(self) -> float:
        """Mean C/(N+I) across all points."""
        vals = [p.result.cnir_db for p in self._points]
        return float(np.mean(vals)) if vals else math.nan

    @property
    def margin_db_mean(self) -> float:
        """Mean margin across all points."""
        vals = [p.result.margin_db for p in self._points]
        return float(np.mean(vals)) if vals else math.nan

    @property
    def throughput_mbps_total(self) -> float:
        """Payload throughput: the sum over beams of each beam's mean throughput.

        Each beam carries one carrier shared by the points it serves, so a
        beam delivers the mean of their throughputs (users spread evenly
        over the served points). Summing grid points instead would count a
        carrier once per point. Zero without a modem.
        """
        return float(
            sum(s.get("throughput_mbps_mean", 0.0) for s in self.per_beam_summary().values())
        )

    def per_beam_summary(self) -> dict[str, dict[str, float]]:
        """Per-beam summary statistics.

        Returns
        -------
        dict[str, dict[str, float]]
            Mapping of ``beam_id`` to ``points_served``, ``sinr_db_mean``
            (NaN when no served point sees interference), ``margin_db_mean``
            and, with a modem, ``throughput_mbps_mean``.
        """
        from collections import defaultdict

        beam_points: dict[str, list[BeamMapPoint]] = defaultdict(list)
        for p in self._points:
            beam_points[p.serving_beam_id].append(p)

        summary = {}
        for bid, pts in beam_points.items():
            sinr_vals = [p.result.sinr_db for p in pts if np.isfinite(p.result.sinr_db)]
            entry = {
                "points_served": float(len(pts)),
                "sinr_db_mean": float(np.mean(sinr_vals)) if sinr_vals else math.nan,
                "margin_db_mean": float(np.mean([p.result.margin_db for p in pts])),
            }
            thr = [p.result.throughput_mbps for p in pts if p.result.throughput_mbps is not None]
            if thr:
                entry["throughput_mbps_mean"] = float(np.mean(thr))
            summary[bid] = entry
        return summary
