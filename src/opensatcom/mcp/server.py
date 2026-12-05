"""MCP server factory for opensatcom.

Follows the family convention (see docs/mcp-conventions.md in the APAB repo):
the singleton is assigned **before** tool modules are imported, so their
module-level ``get_mcp()`` re-enters and receives the partially built instance
instead of recursing.
"""

from __future__ import annotations

import logging
from typing import Any

try:
    try:
        from mcp.server.fastmcp import FastMCP  # type: ignore[attr-defined,unused-ignore]
    except ImportError:  # pragma: no cover - depends on installed SDK generation
        from mcp.server import (
            MCPServer as FastMCP,  # type: ignore[no-redef,attr-defined,unused-ignore]
        )
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError("the MCP server needs the 'mcp' extra: pip install opensatcom[mcp]") from exc

logger = logging.getLogger(__name__)

# Typed loosely because the server class differs between MCP SDK generations
# with the same surface.
_server: Any = None


def _get_server() -> Any:
    """Return the singleton MCP server, registering all tools on first call."""
    global _server
    if _server is not None:
        return _server

    _server = FastMCP(
        name="opensatcom",
        instructions=(
            "opensatcom — satellite communications engineering. Tools for "
            "snapshot link budgets, design-of-experiments trade studies, "
            "Pareto extraction, and HTML report rendering. "
            "Artifacts are returned as file paths, not payloads."
        ),
    )

    import opensatcom.mcp.tools_link  # noqa: F401
    import opensatcom.mcp.tools_report  # noqa: F401
    import opensatcom.mcp.tools_trade  # noqa: F401

    return _server


def get_mcp() -> Any:
    """Return the shared MCP server instance (creating it if needed)."""
    return _get_server()


def run_server(transport: str = "stdio") -> None:
    """Start the MCP server with the given transport."""
    server = _get_server()
    server.run(transport=transport)
