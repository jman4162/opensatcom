"""Sobol sensitivity analysis for trade studies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class SobolResult:
    """Results of a Sobol sensitivity analysis.

    Parameters
    ----------
    param_names : list of str
        Names of the input parameters.
    S1 : numpy.ndarray
        First-order Sobol indices (direct effect of each parameter).
    ST : numpy.ndarray
        Total-order Sobol indices (direct + interaction effects).
    S1_conf : numpy.ndarray
        Confidence intervals for first-order indices.
    ST_conf : numpy.ndarray
        Confidence intervals for total-order indices.
    """

    param_names: list[str]
    S1: np.ndarray
    ST: np.ndarray
    S1_conf: np.ndarray
    ST_conf: np.ndarray


def generate_sobol_samples(
    param_space: dict[str, tuple[float, float]],
    n: int = 1024,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate the Sobol-sequence sample design for Sobol analysis.

    Uses ``SALib.sample.sobol`` (Saltelli's scheme on a scrambled Sobol
    sequence) without second-order terms, which generates ``n * (D + 2)``
    samples for ``D`` parameters.

    Parameters
    ----------
    param_space : dict of str to (float, float)
        Mapping from parameter name to ``(min, max)`` bounds.
    n : int
        Base sample size, a power of two (default 1024). The sequence's
        balance properties, and so the index estimates, need one.
    seed : int or None
        Seed for the scrambling; fixes the design for reproducible runs.

    Returns
    -------
    pd.DataFrame
        One column per parameter, one row per sample point.

    Raises
    ------
    ValueError
        If ``n`` is not a power of two.
    ImportError
        If SALib is not installed.
    """
    if n < 1 or n & (n - 1):
        raise ValueError(f"n must be a power of two for Sobol sampling, got {n}")
    try:
        from SALib.sample import sobol as sobol_sample
    except ImportError:
        raise ImportError(
            "SALib package required for sensitivity analysis. "
            "Install with: pip install 'opensatcom[sensitivity]'"
        )

    names = list(param_space.keys())
    problem: dict[str, Any] = {
        "num_vars": len(names),
        "names": names,
        "bounds": [list(param_space[k]) for k in names],
    }
    samples = sobol_sample.sample(problem, n, calc_second_order=False, seed=seed)
    return pd.DataFrame(samples, columns=names)


def generate_saltelli_samples(
    param_space: dict[str, tuple[float, float]],
    n: int = 1024,
) -> pd.DataFrame:
    """Deprecated alias of :func:`generate_sobol_samples`.

    ``SALib.sample.saltelli`` is deprecated upstream; this calls the Sobol
    sampler, which uses the same design. The Sobol sampler needs ``n`` to
    be a power of two, so any other ``n`` (accepted by earlier versions)
    is rounded up, with a warning. :func:`compute_sobol_indices` takes the
    sample count from the results, so the rounded design analyzes as is.
    """
    import warnings

    warnings.warn(
        "generate_saltelli_samples is deprecated; use generate_sobol_samples",
        DeprecationWarning,
        stacklevel=2,
    )
    if n >= 1 and n & (n - 1):
        rounded = 1 << (n - 1).bit_length()
        warnings.warn(
            f"n = {n} is not a power of two; using n = {rounded} for the Sobol design",
            UserWarning,
            stacklevel=2,
        )
        n = rounded
    return generate_sobol_samples(param_space, n)


def compute_sobol_indices(
    param_space: dict[str, tuple[float, float]],
    results: np.ndarray,
    n: int = 1024,
) -> SobolResult:
    """Compute Sobol sensitivity indices from evaluation results.

    Parameters
    ----------
    param_space : dict of str to (float, float)
        Same parameter space used to generate samples.
    results : numpy.ndarray
        Output values corresponding to each Saltelli sample, shape ``(N_total,)``.
    n : int
        Base sample size used in ``generate_sobol_samples``.

    Returns
    -------
    SobolResult
        First-order and total-order Sobol indices with confidence intervals.

    Raises
    ------
    ImportError
        If SALib is not installed.
    """
    try:
        from SALib.analyze import sobol
    except ImportError:
        raise ImportError(
            "SALib package required for sensitivity analysis. "
            "Install with: pip install 'opensatcom[sensitivity]'"
        )

    names = list(param_space.keys())
    bounds = [list(param_space[k]) for k in names]

    problem: dict[str, Any] = {
        "num_vars": len(names),
        "names": names,
        "bounds": bounds,
    }

    si = sobol.analyze(problem, results, calc_second_order=False, print_to_console=False)

    return SobolResult(
        param_names=names,
        S1=np.array(si["S1"]),
        ST=np.array(si["ST"]),
        S1_conf=np.array(si["S1_conf"]),
        ST_conf=np.array(si["ST_conf"]),
    )
