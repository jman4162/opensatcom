"""Factory functions translating Pydantic config to domain objects."""

from __future__ import annotations

from typing import Any

import numpy as np

from opensatcom.antenna.cosine import CosineRolloffAntenna
from opensatcom.antenna.pam import PamArrayAntenna
from opensatcom.antenna.parametric import ParametricAntenna
from opensatcom.core.models import (
    AntennaPointing,
    LinkInputs,
    RFChainModel,
    Scenario,
    Terminal,
)
from opensatcom.core.protocols import AntennaModel, PropagationModel
from opensatcom.io.config_loader import (
    AcmPolicyConfig,
    AntennaEndConfig,
    BeamConfig,
    FsplComponent,
    GasComponent,
    ModemSection,
    PointingConfig,
    ProjectConfig,
    PropagationSection,
    RainComponent,
    RFChainSection,
    ScenarioSection,
    TerminalSection,
)
from opensatcom.payload.beam import Beam
from opensatcom.payload.beamset import BeamSet
from opensatcom.propagation.composite import CompositePropagation
from opensatcom.propagation.fspl import FreeSpacePropagation


def _build_terminal(cfg: TerminalSection) -> Terminal:
    """Build a Terminal from a config section.

    Parameters
    ----------
    cfg : TerminalSection
        Terminal configuration.

    Returns
    -------
    Terminal
        Constructed terminal dataclass.
    """
    return Terminal(
        name=cfg.name,
        lat_deg=cfg.lat_deg,
        lon_deg=cfg.lon_deg,
        alt_m=cfg.alt_m,
        system_noise_temp_k=cfg.system_noise_temp_k,
    )


def _build_antenna(cfg: AntennaEndConfig) -> AntennaModel:
    """Build an antenna model from config.

    Parameters
    ----------
    cfg : AntennaEndConfig
        Antenna endpoint configuration.

    Returns
    -------
    AntennaModel
        Constructed antenna (parametric, PAM, or coupling-aware).
    """
    # Coupling-aware antenna from EdgeFEM artifact
    if cfg.coupling is not None and cfg.coupling.enabled:
        from opensatcom.antenna.coupling import CouplingAwareAntenna

        # The schema guarantees artifact_path when coupling is enabled.
        assert cfg.coupling.artifact_path is not None
        if cfg.coupling.source == "edgefem_json":
            return CouplingAwareAntenna.from_array_package(
                cfg.coupling.artifact_path,
                patterns_csv_path=cfg.coupling.patterns_csv_path,
                steering_az_deg=cfg.coupling.steering_az_deg,
                steering_el_deg=cfg.coupling.steering_el_deg,
                freq_hz=cfg.coupling.freq_hz,
                pattern_kind=cfg.coupling.pattern_kind,
            )
        return CouplingAwareAntenna.from_npz(
            cfg.coupling.artifact_path,
            steering_az_deg=cfg.coupling.steering_az_deg,
            steering_el_deg=cfg.coupling.steering_el_deg,
            pattern_kind=cfg.coupling.pattern_kind,
        )

    if cfg.model == "pam":
        # The schema guarantees a pam section for model "pam".
        assert cfg.pam is not None
        pam_cfg = cfg.pam
        taper: tuple[str, float] | str | None
        if pam_cfg.taper is None or isinstance(pam_cfg.taper, str):
            taper = pam_cfg.taper
        else:
            taper = (pam_cfg.taper.type, pam_cfg.taper.sidelobe_db)
        steering = None
        if pam_cfg.steering is not None:
            steering = (pam_cfg.steering.theta_deg, pam_cfg.steering.phi_deg)
        return PamArrayAntenna(
            nx=pam_cfg.nx,
            ny=pam_cfg.ny,
            dx_lambda=pam_cfg.dx_lambda,
            dy_lambda=pam_cfg.dy_lambda,
            taper=taper,
            steering=steering,
        )
    if cfg.parametric is None:
        return ParametricAntenna(gain_dbi=0.0)
    return ParametricAntenna(
        gain_dbi=cfg.parametric.gain_dbi,
        scan_loss_model=cfg.parametric.scan_loss_model,
    )


def _build_pointing(cfg: PointingConfig | None) -> AntennaPointing | None:
    """Translate a pointing entry; None keeps the engine's default."""
    if cfg is None:
        return None
    return AntennaPointing(
        mode=cfg.mode,
        boresight_az_deg=cfg.boresight_az_deg,
        boresight_el_deg=cfg.boresight_el_deg,
    )


def _build_propagation(cfg: PropagationSection) -> PropagationModel:
    """Build a propagation model from config.

    Parameters
    ----------
    cfg : PropagationSection
        Propagation configuration with component list.

    Returns
    -------
    PropagationModel
        Composite propagation model.
    """
    from opensatcom.propagation.gas import GaseousAbsorptionP676
    from opensatcom.propagation.rain import RainAttenuationP618
    from opensatcom.propagation.scintillation import ScintillationLoss

    components: list[PropagationModel] = []
    for comp in cfg.components:
        if isinstance(comp, FsplComponent):
            components.append(FreeSpacePropagation())
        elif isinstance(comp, RainComponent):
            components.append(
                RainAttenuationP618(
                    availability_target=comp.availability_target,
                    rain_rate_mm_per_hr=comp.rain_rate_mm_per_hr,
                    climate_region=comp.climate_region,
                    rain_height_km=comp.rain_height_km,
                )
            )
        elif isinstance(comp, GasComponent):
            components.append(
                GaseousAbsorptionP676(
                    water_vapor_density_g_m3=comp.water_vapor_density_g_m3,
                    pressure_hpa=comp.pressure_hpa,
                    temperature_k=comp.temperature_k,
                )
            )
        else:
            components.append(
                ScintillationLoss(
                    availability_target=comp.availability_target,
                    antenna_diameter_m=comp.antenna_diameter_m,
                    antenna_efficiency=comp.antenna_efficiency,
                    wet_refractivity=comp.wet_refractivity,
                )
            )
    if not components:
        components.append(FreeSpacePropagation())
    return CompositePropagation(components)


def _build_rf_chain(cfg: RFChainSection) -> RFChainModel:
    """Build RFChainModel, using cascaded stages if present.

    Parameters
    ----------
    cfg : RFChainSection
        RF chain configuration.

    Returns
    -------
    RFChainModel
        Simple RF chain model (cascaded stages are collapsed).
    """
    if cfg.stages:
        from opensatcom.rf.cascade import CascadedRFChain, RFStage

        stages = [
            RFStage(
                name=s.name,
                gain_db=s.gain_db,
                nf_db=s.nf_db,
                iip3_dbm=s.iip3_dbm,
            )
            for s in cfg.stages
        ]
        cascade = CascadedRFChain(stages, tx_power_w=cfg.tx_power_w)
        return cascade.to_simple_rf_chain()
    return RFChainModel(
        tx_power_w=cfg.tx_power_w,
        tx_losses_db=cfg.tx_losses_db,
        rx_noise_temp_k=cfg.rx_noise_temp_k,
    )


def _build_modem(cfg_modem: ModemSection) -> Any:
    """Build ModemModel from config, defaulting to DVB-S2 built-in table.

    Parameters
    ----------
    cfg_modem : ModemSection
        Modem configuration.

    Returns
    -------
    ModemModel
        Configured modem with ModCod table, curves, and ACM policy.
    """
    from opensatcom.modem.acm import HysteresisACMPolicy
    from opensatcom.modem.dvbs2 import get_dvbs2_modcod_table, get_dvbs2_performance_curves
    from opensatcom.modem.modem import ModemModel

    modcods = get_dvbs2_modcod_table()
    curves = get_dvbs2_performance_curves()
    target_bler = cfg_modem.target_bler

    acm_cfg = cfg_modem.acm_policy or AcmPolicyConfig()
    acm_policy = HysteresisACMPolicy(
        modcods=modcods,
        curves=curves,
        target_bler=target_bler,
        hysteresis_db=acm_cfg.hysteresis_db,
        hold_time_s=acm_cfg.hold_time_s,
    )

    return ModemModel(
        modcods=modcods,
        curves=curves,
        target_bler=target_bler,
        acm_policy=acm_policy,
    )


def _build_scenario(cfg: ScenarioSection) -> Scenario:
    """Build the Scenario dataclass from its config section."""
    return Scenario(
        name=cfg.name,
        direction=cfg.direction,
        freq_hz=cfg.freq_hz,
        bandwidth_hz=cfg.bandwidth_hz,
        polarization=cfg.polarization,
        required_metric=cfg.required_metric,
        required_value=cfg.required_value,
        rx_polarization=cfg.rx_polarization,
        misc=cfg.misc,
        data_rate_bps=cfg.data_rate_bps,
    )


def build_link_inputs_from_config(cfg: ProjectConfig) -> LinkInputs:
    """Build LinkInputs from a validated ProjectConfig.

    Parameters
    ----------
    cfg : ProjectConfig
        Validated project configuration.

    Returns
    -------
    LinkInputs
        Complete link inputs ready for engine evaluation.
    """
    tx_terminal = _build_terminal(cfg.terminals.tx)
    rx_terminal = _build_terminal(cfg.terminals.rx)

    scenario = _build_scenario(cfg.scenario)

    tx_antenna = _build_antenna(cfg.antenna.tx)
    rx_antenna = _build_antenna(cfg.antenna.rx)
    propagation = _build_propagation(cfg.propagation)

    rf_chain = _build_rf_chain(cfg.rf_chain)

    modem = None
    if cfg.modem is not None and cfg.modem.enabled:
        modem = _build_modem(cfg.modem)

    return LinkInputs(
        tx_terminal=tx_terminal,
        rx_terminal=rx_terminal,
        scenario=scenario,
        tx_antenna=tx_antenna,
        rx_antenna=rx_antenna,
        propagation=propagation,
        rf_chain=rf_chain,
        modem=modem,
        tx_pointing=_build_pointing(cfg.antenna.tx.pointing),
        rx_pointing=_build_pointing(cfg.antenna.rx.pointing),
    )


def _build_beam_antenna(beam_cfg: BeamConfig) -> AntennaModel:
    """Build antenna for a beam.

    Uses cosine config if present, otherwise falls back to standard dispatch.

    Parameters
    ----------
    beam_cfg : BeamConfig
        Beam configuration with antenna settings.

    Returns
    -------
    AntennaModel
        Constructed antenna for this beam.
    """
    if beam_cfg.cosine is not None:
        c = beam_cfg.cosine
        return CosineRolloffAntenna(
            peak_gain_dbi=c.peak_gain_dbi,
            theta_3db_deg=c.theta_3db_deg,
            sidelobe_floor_dbi=c.sidelobe_floor_dbi,
            boresight_az_deg=beam_cfg.az_deg,
            boresight_el_deg=beam_cfg.el_deg,
        )
    return _build_antenna(beam_cfg.antenna)


def build_beamset_from_config(cfg: ProjectConfig) -> BeamSet:
    """Build a BeamSet from a validated ProjectConfig with payload section.

    Parameters
    ----------
    cfg : ProjectConfig
        Validated project configuration (must include ``payload``).

    Returns
    -------
    BeamSet
        Constructed beam set with all configured beams.
    """
    if cfg.payload is None:
        raise ValueError("Config must have a 'payload' section for beammap command")

    scenario = _build_scenario(cfg.scenario)

    propagation = _build_propagation(cfg.propagation)

    rf_chain = _build_rf_chain(cfg.rf_chain)

    beams = []
    for bc in cfg.payload.beams:
        ant = _build_beam_antenna(bc)
        beams.append(
            Beam(
                beam_id=bc.beam_id,
                az_deg=bc.az_deg,
                el_deg=bc.el_deg,
                tx_power_w=bc.tx_power_w,
                antenna=ant,
                channel=bc.channel,
                polarization=bc.polarization,
            )
        )

    return BeamSet(beams, scenario, propagation, rf_chain)


def build_beam_grid(cfg: ProjectConfig) -> tuple[np.ndarray, np.ndarray]:
    """Build az/el evaluation grid from config payload section.

    Parameters
    ----------
    cfg : ProjectConfig
        Validated project configuration (must include ``payload``).

    Returns
    -------
    tuple of (numpy.ndarray, numpy.ndarray)
        ``(grid_az, grid_el)`` arrays in degrees.
    """
    if cfg.payload is None:
        raise ValueError("Config must have a 'payload' section")

    az_range = cfg.payload.grid_az_range
    el_range = cfg.payload.grid_el_range
    step = cfg.payload.grid_step_deg

    grid_az = np.arange(az_range[0], az_range[1] + step / 2, step)
    grid_el = np.arange(el_range[0], el_range[1] + step / 2, step)
    return grid_az, grid_el


def snapshot_geometry(cfg: ProjectConfig, inputs: LinkInputs) -> tuple[float, float, float]:
    """Elevation, azimuth and slant range for a snapshot evaluation.

    With a ``geometry`` section the link is evaluated at its elevation and
    azimuth, with the slant range from the terminal altitudes. Without
    one, all three come from the terminals' positions on WGS84.

    Parameters
    ----------
    cfg : ProjectConfig
        Validated project configuration.
    inputs : LinkInputs
        Link inputs built from ``cfg``.

    Returns
    -------
    tuple of float
        ``(elev_deg, az_deg, range_m)`` of the space terminal seen from the
        ground terminal.

    Raises
    ------
    ValueError
        If the space terminal is below the ground terminal's horizon.
    """
    from opensatcom.geometry.slant import slant_range_m
    from opensatcom.link.geometry import ground_terminal, space_terminal, terminal_look_angles

    if cfg.geometry is not None:
        elev = cfg.geometry.elev_deg
        rng = slant_range_m(ground_terminal(inputs).alt_m, space_terminal(inputs).alt_m, elev)
        return elev, cfg.geometry.az_deg, rng
    elev, az, rng = terminal_look_angles(inputs)
    if elev < 0.0:
        raise ValueError(
            f"the space terminal is below the ground terminal's horizon "
            f"(elevation {elev:.1f} deg); move the terminals or add a 'geometry' "
            f"section with elev_deg"
        )
    return elev, az, rng
