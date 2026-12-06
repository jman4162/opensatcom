"""Composite propagation model summing multiple loss components."""

from __future__ import annotations

import math
from collections.abc import Sequence

from opensatcom.core.models import PropagationConditions
from opensatcom.core.protocols import PropagationModel

# Map class names to standard breakdown keys
_COMPONENT_KEY_MAP: dict[str, str] = {
    "FreeSpacePropagation": "fspl_db",
    "RainAttenuationP618": "rain_attenuation_db",
    "GaseousAbsorptionP676": "gaseous_absorption_db",
    "ScintillationLoss": "scintillation_db",
}


class CompositePropagation:
    """Combine path-loss components as ITU-R P.618-13 section 2.5 prescribes.

    Rain and scintillation fades are not additive: the total is
    ``sum(other components) + sqrt(A_rain^2 + A_scint^2)``, where the other
    components (free space, gaseous absorption, anything else) add in dB.
    Without a rain component, scintillation adds directly. The per-component
    values from :meth:`per_component_losses_db` therefore need not sum to
    :meth:`total_path_loss_db`.

    Parameters
    ----------
    components : Sequence of PropagationModel
        Ordered list of propagation models to combine.

    Examples
    --------
    >>> from opensatcom.propagation import FreeSpacePropagation
    >>> comp = CompositePropagation([FreeSpacePropagation()])
    """

    def __init__(self, components: Sequence[PropagationModel]) -> None:
        self.components = components

    def total_path_loss_db(
        self,
        f_hz: float,
        elev_deg: float,
        range_m: float,
        cond: PropagationConditions,
    ) -> float:
        """Compute total composite path loss.

        Parameters
        ----------
        f_hz : float
            Carrier frequency in Hz.
        elev_deg : float
            Elevation angle in degrees.
        range_m : float
            Slant range in metres.
        cond : PropagationConditions
            Environmental conditions.

        Returns
        -------
        float
            Total path loss in dB with rain and scintillation combined in
            root-sum-square.
        """
        from opensatcom.propagation.rain import RainAttenuationP618
        from opensatcom.propagation.scintillation import ScintillationLoss

        additive = 0.0
        rain = 0.0
        scint = 0.0
        has_rain = False
        for c in self.components:
            loss = c.total_path_loss_db(f_hz, elev_deg, range_m, cond)
            if isinstance(c, RainAttenuationP618):
                rain += loss
                has_rain = True
            elif isinstance(c, ScintillationLoss):
                scint += loss
            else:
                additive += loss
        if not has_rain:
            return additive + scint
        return additive + math.hypot(rain, scint)

    def per_component_losses_db(
        self,
        f_hz: float,
        elev_deg: float,
        range_m: float,
        cond: PropagationConditions,
    ) -> dict[str, float]:
        """Compute per-component path losses.

        Parameters
        ----------
        f_hz : float
            Carrier frequency in Hz.
        elev_deg : float
            Elevation angle in degrees.
        range_m : float
            Slant range in metres.
        cond : PropagationConditions
            Environmental conditions.

        Returns
        -------
        dict of str to float
            Mapping from component key name to its loss in dB.
            Keys use standard names: ``fspl_db``, ``rain_attenuation_db``,
            ``gaseous_absorption_db``, ``scintillation_db``.
        """
        result: dict[str, float] = {}
        for comp in self.components:
            class_name = type(comp).__name__
            key = _COMPONENT_KEY_MAP.get(class_name, f"{class_name}_db")
            result[key] = comp.total_path_loss_db(f_hz, elev_deg, range_m, cond)
        return result
