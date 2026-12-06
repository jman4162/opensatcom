"""Batch runner for evaluating DOE parameter cases."""

from __future__ import annotations

import copy
from typing import Any

import pandas as pd

from opensatcom.io.config_loader import PARAMETER_ALIASES, resolve_parameter_path

#: Base configuration used when no base config is given: a clear-sky GEO
#: downlink at 30 deg elevation with parametric antennas.
DEFAULT_BASE_CONFIG: dict[str, Any] = {
    "project": {"name": "batch"},
    "scenario": {
        "name": "batch",
        "direction": "downlink",
        "freq_hz": 12e9,
        "bandwidth_hz": 36e6,
        "polarization": "RHCP",
        "required_metric": "ebn0_db",
        "required_value": 10.0,
    },
    "terminals": {
        "tx": {"name": "tx", "lat_deg": 0.0, "lon_deg": 0.0, "alt_m": 35_786e3},
        # The receive temperature lives in rf_chain so the rx_noise_temp_k
        # alias varies it (a terminal system_noise_temp_k would override it).
        "rx": {"name": "rx", "lat_deg": 0.0, "lon_deg": 0.0, "alt_m": 0.0},
    },
    "geometry": {"elev_deg": 30.0},
    "antenna": {
        "tx": {"model": "parametric", "parametric": {"gain_dbi": 30.0}},
        "rx": {"model": "parametric", "parametric": {"gain_dbi": 30.0}},
    },
    "rf_chain": {"tx_power_w": 100.0, "rx_noise_temp_k": 290.0},
    "propagation": {"components": [{"type": "fspl"}]},
}


class BatchRunner:
    """Evaluates a DataFrame of parameter cases against a base config.

    Each row in the cases DataFrame is one design point. Each column names
    a parameter: an alias from
    :data:`opensatcom.io.config_loader.PARAMETER_ALIASES` (``freq_hz``,
    ``tx_power_w``, ``elev_deg``, ...) or a dotted path into the config
    (``antenna.tx.parametric.gain_dbi``, ``propagation.components.1.
    rain_rate_mm_per_hr``). The runner writes each case into a copy of the
    base config, validates it against the strict schema and evaluates the
    snapshot link budget. An unknown name is an error, never ignored.

    The geometry comes from the terminal positions unless the config has a
    ``geometry`` section or the case sets ``elev_deg``.

    Parameters
    ----------
    base_config_path : str or None
        Path to a base YAML config, used when :meth:`run` gets no
        ``base_config``. Without either, :data:`DEFAULT_BASE_CONFIG` is used.
    """

    def __init__(self, base_config_path: str | None = None) -> None:
        self._base_config_path = base_config_path

    def run(
        self,
        cases_df: pd.DataFrame,
        base_config: dict[str, Any] | None = None,
        parallel: bool = False,
    ) -> pd.DataFrame:
        """Run batch evaluation.

        Parameters
        ----------
        cases_df : pd.DataFrame
            Parameter combinations. Columns are aliases or dotted config paths.
        base_config : dict or None
            Base configuration the case parameters override.
        parallel : bool
            Use multiprocessing for parallel evaluation.

        Returns
        -------
        pd.DataFrame
            The case columns followed by ``elev_deg``, ``az_deg``,
            ``range_m``, ``eirp_dbw``, ``gt_dbk``, ``path_loss_db``,
            ``cn0_dbhz``, ``ebn0_db`` and ``margin_db``, plus
            ``throughput_mbps`` and ``selected_modcod`` when the config
            enables a modem.

        Raises
        ------
        ValueError
            If a column is not a known parameter, or a case does not validate.
        """
        base = self._resolve_base(base_config)
        for name in cases_df.columns:
            resolve_parameter_path(str(name))
        cases = [{str(k): v for k, v in row.items()} for row in cases_df.to_dict("records")]
        if parallel:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor() as executor:
                results = list(executor.map(_eval_wrapper, [(c, base) for c in cases]))
        else:
            results = [evaluate_case(c, base) for c in cases]
        return pd.DataFrame(results)

    def _resolve_base(self, base_config: dict[str, Any] | None) -> dict[str, Any]:
        if base_config is not None:
            return base_config
        if self._base_config_path is not None:
            import yaml

            with open(self._base_config_path) as f:
                loaded: dict[str, Any] = yaml.safe_load(f)
            return loaded
        return DEFAULT_BASE_CONFIG


def apply_case(base: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``base`` with each case parameter written in.

    Parameters
    ----------
    base : dict
        Base configuration (not modified).
    case : dict
        Parameter name (alias or dotted path) -> value.

    Returns
    -------
    dict
        The merged configuration, not yet validated.

    Raises
    ------
    ValueError
        If a name is neither an alias nor a dotted path, a list index in
        a path is out of range, or a path descends through a value.
    """
    result = copy.deepcopy(base)
    for name, value in case.items():
        keys = resolve_parameter_path(name).split(".")
        node: Any = result
        for depth, key in enumerate(keys[:-1]):
            if isinstance(node, list):
                node = _list_item(node, key, keys[: depth + 1], name)
            else:
                child = node.get(key)
                if child is None:
                    # Absent, or an optional section left null in the base.
                    child = node[key] = {}
                elif not isinstance(child, (dict, list)):
                    raise ValueError(
                        f"parameter {name!r}: {'.'.join(keys[: depth + 1])} is a value, "
                        f"not a section"
                    )
                node = child
        leaf = keys[-1]
        if isinstance(node, list):
            index = _list_index(node, leaf, keys, name)
            node[index] = _plain(value)
        else:
            node[leaf] = _plain(value)
    return result


def evaluate_case(case: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    """Evaluate one design point against a base configuration.

    Parameters
    ----------
    case : dict
        Parameter name -> value.
    base : dict
        Base configuration.

    Returns
    -------
    dict
        The case values followed by the geometry and link metrics.
    """
    from opensatcom.cli.builders import build_link_inputs_from_config, snapshot_geometry
    from opensatcom.core.models import PropagationConditions
    from opensatcom.io.config_loader import ProjectConfig
    from opensatcom.link.engine import DefaultLinkEngine

    cfg = ProjectConfig.model_validate(apply_case(base, case))
    inputs = build_link_inputs_from_config(cfg)
    elev_deg, az_deg, range_m = snapshot_geometry(cfg, inputs)
    out = DefaultLinkEngine().evaluate_snapshot(
        elev_deg=elev_deg,
        az_deg=az_deg,
        range_m=range_m,
        inputs=inputs,
        cond=PropagationConditions(),
    )

    result = dict(case)
    result.update(
        {
            "elev_deg": elev_deg,
            "az_deg": az_deg,
            "range_m": range_m,
            "eirp_dbw": out.eirp_dbw,
            "gt_dbk": out.gt_dbk,
            "path_loss_db": out.path_loss_db,
            "cn0_dbhz": out.cn0_dbhz,
            "ebn0_db": out.ebn0_db,
            "margin_db": out.margin_db,
        }
    )
    if inputs.modem is not None:
        result["throughput_mbps"] = out.throughput_mbps
        result["selected_modcod"] = out.selected_modcod
    return result


def _eval_wrapper(args: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    """Top-level wrapper for multiprocessing (must be picklable)."""
    case, base = args
    return evaluate_case(case, base)


def _plain(value: Any) -> Any:
    """NumPy scalars to Python scalars, so the schema sees plain numbers."""
    item = getattr(value, "item", None)
    return item() if callable(item) else value


def _list_index(node: list[Any], key: str, keys: list[str], name: str) -> int:
    try:
        index = int(key)
    except ValueError:
        raise ValueError(
            f"trade parameter {name!r}: {'.'.join(keys)} is a list; use an index"
        ) from None
    if not -len(node) <= index < len(node):
        raise ValueError(
            f"trade parameter {name!r}: index {index} out of range for "
            f"{'.'.join(keys[:-1])} (length {len(node)})"
        )
    return index


def _list_item(node: list[Any], key: str, keys: list[str], name: str) -> Any:
    return node[_list_index(node, key, keys, name)]


__all__ = [
    "DEFAULT_BASE_CONFIG",
    "PARAMETER_ALIASES",
    "BatchRunner",
    "apply_case",
    "evaluate_case",
]
