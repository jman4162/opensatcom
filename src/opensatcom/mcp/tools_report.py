"""MCP tool for rendering snapshot reports."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field

from opensatcom.mcp.server import get_mcp

logger = logging.getLogger(__name__)
mcp = get_mcp()


def _reject_path_traversal(path: str) -> Path:
    """Refuse any path containing parent-directory traversal."""
    p = Path(path)
    if ".." in p.parts:
        raise ValueError(f"path {path!r} contains '..' traversal and is not allowed")
    return p


@mcp.tool()
async def report_render_snapshot(
    breakdown: Annotated[
        dict[str, Any],
        Field(description="Link budget breakdown, as returned by link_snapshot under 'breakdown'"),
    ],
    config: Annotated[
        dict[str, Any], Field(description="Project configuration the budget was computed from")
    ],
    output_path: Annotated[str, Field(description="Path for the rendered HTML report")],
) -> dict[str, Any]:
    """Render a snapshot link-budget breakdown to an HTML report."""
    try:
        from opensatcom.reports.snapshot import render_snapshot_report

        out = _reject_path_traversal(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        breakdown_f = {key: float(value) for key, value in breakdown.items()}
        written = render_snapshot_report(breakdown_f, dict(config), out)
        logger.info("report_render_snapshot: wrote %s", written)
        return {"output_path": str(written), "status": "saved"}
    except Exception as e:
        logger.exception("report_render_snapshot failed")
        return {"error": str(e), "status": "failed"}
