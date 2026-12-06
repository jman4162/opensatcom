"""MCP tool for rendering snapshot reports."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field

from opensatcom.mcp.server import get_mcp

logger = logging.getLogger(__name__)
mcp = get_mcp()


#: Environment variable naming the directory MCP tools may write under.
OUTPUT_DIR_ENV = "OPENSATCOM_MCP_OUTPUT_DIR"


def output_root() -> Path:
    """Directory MCP tools write under: ``$OPENSATCOM_MCP_OUTPUT_DIR``, else the cwd."""
    return Path(os.environ.get(OUTPUT_DIR_ENV) or os.getcwd()).resolve()


def _confine(path: str) -> Path:
    """Resolve ``path`` against the output root and refuse anything outside it.

    Relative paths are taken from the root. The check runs on the fully
    resolved path, so ``..`` segments and symlinks cannot leave the root.
    """
    root = output_root()
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(
            f"path {path!r} resolves outside the output directory {root}; "
            f"set {OUTPUT_DIR_ENV} to change it"
        )
    return resolved


@mcp.tool()
async def report_render_snapshot(
    breakdown: Annotated[
        dict[str, Any],
        Field(description="Link budget breakdown, as returned by link_snapshot under 'breakdown'"),
    ],
    config: Annotated[
        dict[str, Any], Field(description="Project configuration the budget was computed from")
    ],
    output_path: Annotated[
        str,
        Field(
            description=(
                "Path for the rendered HTML report, relative to the server's output "
                "directory (OPENSATCOM_MCP_OUTPUT_DIR, else its working directory)"
            )
        ),
    ],
) -> dict[str, Any]:
    """Render a snapshot link-budget breakdown to an HTML report."""
    try:
        from opensatcom.reports.snapshot import render_snapshot_report

        out = _confine(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        breakdown_f = {key: float(value) for key, value in breakdown.items()}
        written = render_snapshot_report(breakdown_f, dict(config), out)
        logger.info("report_render_snapshot: wrote %s", written)
        return {"output_path": str(written), "status": "saved"}
    except Exception as e:
        logger.exception("report_render_snapshot failed")
        return {"error": str(e), "status": "failed"}
