# Trade Studies

Design of experiments, batch evaluation, and Pareto extraction for parametric trade studies.

## Requirements Template

::: opensatcom.trades.requirements.RequirementsTemplate

## Design of Experiments

::: opensatcom.trades.doe.DesignOfExperiments

## Batch Runner

::: opensatcom.trades.batch.BatchRunner

## Pareto Extraction

::: opensatcom.trades.pareto
    options:
      members:
        - extract_pareto_front
        - plot_pareto

## Sensitivity Analysis

::: opensatcom.trades.sensitivity
    options:
      members:
        - generate_sobol_samples
        - compute_sobol_indices
        - SobolResult
