"""sysml2kit verification engine: one snapshot link budget per call.

``run_link(payload)`` is registered under the ``sysml2kit.engines``
entry-point group as ``opensatcom-link``, so a SysML v2 analysis case
carrying a ``verificationBinding`` that names this engine evaluates a
link budget and checks requirements against the returned metrics.

The payload is a ProjectConfig-shaped mapping (the same sections
``load_config`` reads from YAML) plus a ``snapshot`` section:

- ``elev_deg`` (required): link elevation angle,
- ``az_deg`` (default 0.0),
- ``range_m`` (default: slant range from terminal altitudes and elevation),
- ``rain_rate_mm_per_hr`` (default: clear sky).

The snapshot's ``margin_db`` is returned as ``link_margin_db`` to match
the metric key phased-array-systems emits, so one requirement can be
verified by either engine. Non-scalar outputs are dropped: the sysml2kit
engine contract is a flat mapping of scalars.
"""

from dataclasses import asdict
from typing import Any


def run_link(payload: dict[str, Any]) -> dict[str, Any]:
    """Evaluate one snapshot link budget from a config payload."""
    from opensatcom.cli.builders import build_link_inputs_from_config
    from opensatcom.core.models import PropagationConditions
    from opensatcom.geometry.slant import slant_range_m
    from opensatcom.io.config_loader import ProjectConfig
    from opensatcom.link.engine import DefaultLinkEngine

    payload = dict(payload)
    snapshot = dict(payload.pop("snapshot", None) or {})
    if "elev_deg" not in snapshot:
        raise ValueError("payload must carry snapshot.elev_deg")
    elev_deg = float(snapshot["elev_deg"])

    cfg = ProjectConfig.model_validate(payload)
    inputs = build_link_inputs_from_config(cfg)

    range_m = snapshot.get("range_m")
    if range_m is None:
        range_m = slant_range_m(inputs.rx_terminal.alt_m, inputs.tx_terminal.alt_m, elev_deg)

    rain = snapshot.get("rain_rate_mm_per_hr")
    cond = PropagationConditions(rain_rate_mm_per_hr=float(rain) if rain is not None else None)
    out = DefaultLinkEngine().evaluate_snapshot(
        elev_deg=elev_deg,
        az_deg=float(snapshot.get("az_deg", 0.0)),
        range_m=float(range_m),
        inputs=inputs,
        cond=cond,
    )

    result = asdict(out)
    result["link_margin_db"] = result.pop("margin_db")
    result["elev_deg"] = elev_deg
    result["range_m"] = float(range_m)
    return {
        key: value
        for key, value in result.items()
        if value is None or isinstance(value, (int, float, str, bool))
    }
