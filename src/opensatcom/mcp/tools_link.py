"""MCP tools for snapshot link budgets.

Conventions (family-wide; see docs/mcp-conventions.md in the APAB repo): flat
scalar parameters, every one annotated with a description; heavy imports inside
function bodies; plain dict returns with artifact paths rather than payloads;
errors returned as ``{"error", "status": "failed"}``, never raised.
"""

from __future__ import annotations

import logging
from typing import Annotated, Any

from pydantic import Field

from opensatcom.mcp.server import get_mcp

logger = logging.getLogger(__name__)
mcp = get_mcp()

ConfigDict = Annotated[
    dict[str, Any],
    Field(
        description=(
            "Project configuration as a JSON object, same schema as the YAML the "
            "CLI consumes (sections: project, scenario, terminals, antenna, "
            "rf_chain, propagation, modem, ...)"
        )
    ),
]


@mcp.tool()
async def link_validate_config(config: ConfigDict) -> dict[str, Any]:
    """Validate a project configuration against the schema without running anything."""
    try:
        from pydantic import ValidationError

        from opensatcom.io.config_loader import ProjectConfig

        try:
            ProjectConfig.model_validate(config)
        except ValidationError as ve:
            errors = [
                {"loc": ".".join(str(part) for part in err["loc"]), "msg": err["msg"]}
                for err in ve.errors()
            ]
            logger.info("link_validate_config: %d error(s)", len(errors))
            return {"ok": False, "errors": errors, "status": "completed"}

        logger.info("link_validate_config: ok")
        return {"ok": True, "errors": [], "status": "completed"}
    except Exception as e:
        logger.exception("link_validate_config failed")
        return {"error": str(e), "status": "failed"}


@mcp.tool()
async def link_snapshot(
    config: ConfigDict,
    elev_deg: Annotated[
        float | None,
        Field(
            description=(
                "Elevation angle to the satellite (degrees); taken from the config's "
                "geometry section or terminal positions when omitted"
            )
        ),
    ] = None,
    az_deg: Annotated[
        float, Field(description="Azimuth angle to the satellite (degrees), with elev_deg")
    ] = 0.0,
    range_m: Annotated[
        float | None,
        Field(
            description=(
                "Slant range (metres), with elev_deg; computed from the terminal "
                "altitudes and elevation when omitted"
            )
        ),
    ] = None,
    rain_rate_mm_per_hr: Annotated[
        float | None,
        Field(
            description=(
                "Rain rate exceeded for 0.01% of an average year, R0.01 (mm/h), for the "
                "config's rain component; its own setting applies when omitted"
            )
        ),
    ] = None,
) -> dict[str, Any]:
    """Evaluate a single snapshot link budget and return every output metric."""
    try:
        from dataclasses import asdict

        from opensatcom.cli.builders import build_link_inputs_from_config, snapshot_geometry
        from opensatcom.core.models import PropagationConditions
        from opensatcom.geometry.slant import slant_range_m
        from opensatcom.io.config_loader import ProjectConfig
        from opensatcom.link.engine import DefaultLinkEngine
        from opensatcom.link.geometry import ground_terminal, space_terminal

        cfg = ProjectConfig.model_validate(config)
        inputs = build_link_inputs_from_config(cfg)

        if elev_deg is None:
            elev_deg, az_deg, resolved_range_m = snapshot_geometry(cfg, inputs)
        elif range_m is None:
            resolved_range_m = slant_range_m(
                ground_terminal(inputs).alt_m, space_terminal(inputs).alt_m, elev_deg
            )
        else:
            resolved_range_m = range_m

        cond = PropagationConditions(rain_rate_mm_per_hr=rain_rate_mm_per_hr)
        logger.info(
            "link_snapshot: elev=%.1f deg range=%.0f m rain=%s",
            elev_deg,
            resolved_range_m,
            rain_rate_mm_per_hr,
        )
        out = DefaultLinkEngine().evaluate_snapshot(
            elev_deg=elev_deg, az_deg=az_deg, range_m=resolved_range_m, inputs=inputs, cond=cond
        )

        result = asdict(out)
        result["elev_deg"] = elev_deg
        result["az_deg"] = az_deg
        result["range_m"] = resolved_range_m
        result["status"] = "completed"
        logger.info("link_snapshot: margin=%.2f dB", out.margin_db)
        return result
    except Exception as e:
        logger.exception("link_snapshot failed")
        return {"error": str(e), "status": "failed"}
