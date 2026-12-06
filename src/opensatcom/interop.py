"""sysml2kit verification engine: one snapshot link budget per call.

``run_link(payload)`` is registered under the ``sysml2kit.engines``
entry-point group as ``opensatcom-link``, so a SysML v2 analysis case
carrying a ``verificationBinding`` that names this engine evaluates a
link budget and checks requirements against the returned metrics.

The payload is a ProjectConfig-shaped mapping (the same sections
``load_config`` reads from YAML, validated by the same strict schema)
plus a ``snapshot`` section:

- ``elev_deg`` (required, 0 to 90): elevation of the space terminal seen
  from the ground terminal,
- ``az_deg`` (default 0.0),
- ``range_m`` (default: slant range from the ground and space terminal
  altitudes at ``elev_deg``),
- ``rain_rate_mm_per_hr``: R0.01, the rain rate exceeded for 0.01 % of an
  average year (ITU-R P.837); needs a ``rain`` propagation component,
- ``availability_target``: the fraction of the year the fades are not
  exceeded (e.g. 0.999); needs a ``rain`` or ``scintillation`` component.

A null value means "use the default"; any other snapshot key is an error,
so a misspelt override cannot fall back to a default unnoticed.

The snapshot's ``margin_db`` is returned as ``link_margin_db`` to match
the metric key phased-array-systems emits, so one requirement can be
verified by either engine. The itemized breakdown (``fspl_db``,
``rain_attenuation_db``, antenna gains, ``rx_system_temp_k``, ...) is
merged into the result. The sysml2kit engine contract is a flat mapping
of scalars, so non-scalar outputs are dropped.

Relative file paths in the payload (``coupling.artifact_path``,
``coupling.patterns_csv_path``) resolve against the process's working
directory: sysml2kit passes the engine the payload only, not the
directory of the model that referenced it. Use absolute paths there.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any

SNAPSHOT_KEYS = frozenset(
    {"elev_deg", "az_deg", "range_m", "rain_rate_mm_per_hr", "availability_target"}
)
_RAIN_TYPES = frozenset({"rain", "itur_rain"})
_FADE_TYPES = _RAIN_TYPES | {"scintillation"}


def _finite(snapshot: dict[str, Any], key: str) -> float | None:
    value = snapshot.get(key)
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"snapshot.{key} must be finite, got {value!r}")
    return number


def run_link(payload: dict[str, Any]) -> dict[str, Any]:
    """Evaluate one snapshot link budget from a config payload.

    Parameters
    ----------
    payload : dict
        ProjectConfig sections plus a ``snapshot`` section (see the
        module docstring).

    Returns
    -------
    dict
        Flat mapping of scalar metrics, including ``link_margin_db``,
        ``elev_deg`` and ``range_m``.

    Raises
    ------
    ValueError
        For a missing or out-of-range ``elev_deg``, a non-positive
        ``range_m``, an unknown snapshot key, a rain rate or availability
        target with no propagation component to use it, or a config that
        fails schema validation.
    """
    from opensatcom.cli.builders import build_link_inputs_from_config
    from opensatcom.core.models import PropagationConditions
    from opensatcom.geometry.slant import slant_range_m
    from opensatcom.io.config_loader import ProjectConfig
    from opensatcom.link.engine import DefaultLinkEngine
    from opensatcom.link.geometry import ground_terminal, space_terminal

    payload = dict(payload)
    snapshot = dict(payload.pop("snapshot", None) or {})
    unknown = sorted(set(snapshot) - SNAPSHOT_KEYS)
    if unknown:
        raise ValueError(
            f"unknown snapshot key(s) {unknown}; expected some of {sorted(SNAPSHOT_KEYS)}"
        )

    elev_deg = _finite(snapshot, "elev_deg")
    if elev_deg is None:
        raise ValueError("payload must carry snapshot.elev_deg")
    if not 0.0 <= elev_deg <= 90.0:
        raise ValueError(f"snapshot.elev_deg must be between 0 and 90, got {elev_deg:g}")
    az_deg = _finite(snapshot, "az_deg")
    range_m = _finite(snapshot, "range_m")
    if range_m is not None and range_m <= 0.0:
        raise ValueError(f"snapshot.range_m must be positive, got {range_m:g}")
    rain = _finite(snapshot, "rain_rate_mm_per_hr")
    availability = _finite(snapshot, "availability_target")

    cfg = ProjectConfig.model_validate(payload)
    types = {component.type for component in cfg.propagation.components}
    if rain is not None and not types & _RAIN_TYPES:
        raise ValueError(
            "snapshot.rain_rate_mm_per_hr needs a 'rain' propagation component; "
            "without one the margin would be the clear-sky value"
        )
    if availability is not None and not types & _FADE_TYPES:
        raise ValueError(
            "snapshot.availability_target needs a 'rain' or 'scintillation' propagation "
            "component; without one it changes nothing"
        )

    inputs = build_link_inputs_from_config(cfg)
    if range_m is None:
        range_m = slant_range_m(
            ground_terminal(inputs).alt_m, space_terminal(inputs).alt_m, elev_deg
        )

    cond = PropagationConditions(rain_rate_mm_per_hr=rain, availability_target=availability)
    out = DefaultLinkEngine().evaluate_snapshot(
        elev_deg=elev_deg,
        az_deg=az_deg if az_deg is not None else 0.0,
        range_m=range_m,
        inputs=inputs,
        cond=cond,
    )

    result = asdict(out)
    breakdown = result.pop("breakdown", None) or {}
    result["link_margin_db"] = result.pop("margin_db")
    result["elev_deg"] = elev_deg
    result["range_m"] = range_m
    for key, value in breakdown.items():
        if key != "margin_db" and key not in result:
            result[key] = value
    return {
        key: value
        for key, value in result.items()
        if value is None or isinstance(value, (int, float, str, bool))
    }
