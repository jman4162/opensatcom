"""MCP tools for trade studies: DOE generation, batch evaluation, Pareto."""

from __future__ import annotations

import logging
from typing import Annotated, Any

from pydantic import Field

from opensatcom.mcp.server import get_mcp

logger = logging.getLogger(__name__)
mcp = get_mcp()


@mcp.tool()
async def trade_doe(
    parameter_space: Annotated[
        dict[str, Any],
        Field(
            description=(
                "Mapping of parameter path to [low, high] bounds, "
                "e.g. {'rf_chain.tx_power_w': [50, 400]}"
            )
        ),
    ],
    n_samples: Annotated[int, Field(description="Number of design points to generate")] = 64,
    method: Annotated[
        str, Field(description="Sampling method: lhs, random, or full_factorial")
    ] = "lhs",
    seed: Annotated[int, Field(description="Random seed for reproducibility")] = 42,
) -> dict[str, Any]:
    """Generate a design-of-experiments sample over a parameter space."""
    try:
        from opensatcom.trades.doe import DesignOfExperiments

        space = {key: (float(lo), float(hi)) for key, (lo, hi) in parameter_space.items()}
        doe = DesignOfExperiments(space)
        cases = doe.generate(n_samples=n_samples, method=method, seed=seed)
        logger.info("trade_doe: %d cases over %d parameters", len(cases), len(space))
        return {
            "cases": cases.to_dict("records"),
            "n_cases": int(len(cases)),
            "status": "completed",
        }
    except Exception as e:
        logger.exception("trade_doe failed")
        return {"error": str(e), "status": "failed"}


@mcp.tool()
async def trade_batch(
    cases: Annotated[
        list[dict[str, Any]],
        Field(description="Design points as records; keys are parameter paths into the config"),
    ],
    base_config: Annotated[
        dict[str, Any],
        Field(description="Base project configuration the case overrides are applied to"),
    ],
) -> dict[str, Any]:
    """Evaluate a batch of design points against a base configuration."""
    try:
        import pandas as pd

        from opensatcom.io.config_loader import ProjectConfig
        from opensatcom.trades.batch import BatchRunner

        # Validate the base config up front so errors name the schema, not a case.
        ProjectConfig.model_validate(base_config)

        results = BatchRunner().run(pd.DataFrame(cases), base_config=dict(base_config))
        logger.info("trade_batch: evaluated %d cases", len(results))
        return {
            "results": results.to_dict("records"),
            "n_cases": int(len(results)),
            "status": "completed",
        }
    except Exception as e:
        logger.exception("trade_batch failed")
        return {"error": str(e), "status": "failed"}


@mcp.tool()
async def trade_pareto(
    results: Annotated[list[dict[str, Any]], Field(description="Result records from trade_batch")],
    x: Annotated[str, Field(description="Column name for the x objective")],
    y: Annotated[str, Field(description="Column name for the y objective")],
    minimize_x: Annotated[bool, Field(description="Minimize the x objective")] = True,
    minimize_y: Annotated[bool, Field(description="Minimize the y objective")] = False,
) -> dict[str, Any]:
    """Extract the Pareto-optimal rows from trade-study results."""
    try:
        import pandas as pd

        from opensatcom.trades.pareto import extract_pareto_front

        front = extract_pareto_front(
            pd.DataFrame(results), x, y, minimize_x=minimize_x, minimize_y=minimize_y
        )
        logger.info("trade_pareto: %d of %d points on the front", len(front), len(results))
        return {
            "front": front.to_dict("records"),
            "n_front": int(len(front)),
            "status": "completed",
        }
    except Exception as e:
        logger.exception("trade_pareto failed")
        return {"error": str(e), "status": "failed"}
