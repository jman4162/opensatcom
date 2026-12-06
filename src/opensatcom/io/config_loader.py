"""YAML config loading with Pydantic v2 validation.

All configuration sections are Pydantic ``BaseModel`` subclasses loaded
from a YAML file via :func:`load_config`. Fields use SI units where
applicable and match the names used in the corresponding core datamodels.

The schema is strict: a key that is not listed here is an error, not a
silently ignored setting, and every listed key reaches the model it
configures.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Polarization = Literal["RHCP", "LHCP", "H", "V"]
RequiredMetric = Literal["ebn0_db", "cn0_dbhz", "throughput_mbps"]
#: ITU-R P.837-1 rain climate regions.
ClimateRegion = Literal["A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M", "N", "P", "Q"]
Fraction = Annotated[float, Field(gt=0.0, lt=1.0)]


class _Strict(BaseModel):
    """Base for every section: unknown keys are validation errors."""

    model_config = ConfigDict(extra="forbid")


class ProjectSection(_Strict):
    """Project metadata and output settings.

    ``seed`` drives the DOE and sensitivity sampling.
    """

    name: str
    seed: int = 42
    output_dir: str = "./runs"


class ScenarioSection(_Strict):
    """Link scenario configuration (frequency, bandwidth, polarization).

    ``data_rate_bps`` is the information bit rate for Eb/N0; it defaults
    to ``bandwidth_hz`` and is ignored when a modem sets the rate.
    """

    name: str
    direction: Literal["uplink", "downlink"]
    freq_hz: float = Field(gt=0.0)
    bandwidth_hz: float = Field(gt=0.0)
    polarization: Polarization
    rx_polarization: Polarization | None = None
    required_metric: RequiredMetric
    required_value: float
    data_rate_bps: float | None = Field(default=None, gt=0.0)
    misc: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _throughput_requirement_positive(self) -> ScenarioSection:
        if self.required_metric == "throughput_mbps" and self.required_value <= 0.0:
            raise ValueError(
                "scenario.required_value must be positive for required_metric "
                "'throughput_mbps' (the margin is 10 log10(throughput / required_value))"
            )
        return self


class TerminalSection(_Strict):
    """Single terminal definition (ground station or satellite)."""

    name: str
    lat_deg: float = Field(ge=-90.0, le=90.0)
    lon_deg: float
    alt_m: float
    system_noise_temp_k: float | None = Field(default=None, gt=0.0)


class TerminalsSection(_Strict):
    """TX and RX terminal pair."""

    tx: TerminalSection
    rx: TerminalSection


class GeometrySection(_Strict):
    """Snapshot geometry override for ``opensatcom run``.

    Without it the elevation, azimuth and slant range come from the
    terminal positions. With it the link is evaluated at this elevation
    and azimuth, with the slant range from the terminal altitudes.
    """

    elev_deg: float = Field(ge=0.0, le=90.0)
    az_deg: float = 0.0


class ParametricAntennaConfig(_Strict):
    """Configuration for a fixed-gain parametric antenna."""

    gain_dbi: float = 0.0
    scan_loss_model: Literal["none", "cosine"] = "none"


class PamTaperConfig(_Strict):
    """Named amplitude taper with a sidelobe level."""

    type: str
    sidelobe_db: float


class PamSteeringConfig(_Strict):
    """Fixed beam direction in the array frame."""

    theta_deg: float = Field(ge=0.0, le=90.0)
    phi_deg: float = 0.0


class PamAntennaConfig(_Strict):
    """Configuration for a PAM phased-array antenna.

    ``taper`` is a taper name (``"hamming"``) or ``{type, sidelobe_db}``.
    ``steering`` fixes the beam; without it the beam tracks the target.
    """

    nx: int = Field(default=1, ge=1)
    ny: int = Field(default=1, ge=1)
    dx_lambda: float = Field(default=0.5, gt=0.0)
    dy_lambda: float = Field(default=0.5, gt=0.0)
    taper: str | PamTaperConfig | None = None
    steering: PamSteeringConfig | None = None


class CouplingConfig(_Strict):
    """EdgeFEM mutual-coupling configuration.

    ``source`` selects the artifact format: ``"edgefem"`` loads the
    ``.npz`` shape via ``CouplingAwareAntenna.from_npz``;
    ``"edgefem_json"`` loads an ``EdgeFEM_ArrayPackage`` JSON (plus the
    companion patterns CSV named by ``patterns_csv_path``) via
    ``from_array_package``.
    """

    enabled: bool = False
    source: Literal["edgefem", "edgefem_json"] = "edgefem"
    artifact_path: str | None = None
    #: Companion embedded-patterns CSV for source="edgefem_json".
    patterns_csv_path: str | None = None
    steering_az_deg: float = 0.0
    steering_el_deg: float = 0.0
    #: "embedded" (EdgeFEM's export: coupling already in the patterns) or
    #: "isolated" (lone-element patterns; active mismatch is applied).
    pattern_kind: Literal["embedded", "isolated"] = "embedded"
    #: Frequency to take from a multi-frequency ArrayPackage (nearest).
    freq_hz: float | None = None

    @model_validator(mode="after")
    def _artifact_when_enabled(self) -> CouplingConfig:
        if self.enabled and self.artifact_path is None:
            raise ValueError("coupling.artifact_path is required when coupling is enabled")
        if self.freq_hz is not None and self.source != "edgefem_json":
            raise ValueError(
                "coupling.freq_hz selects a frequency from an EdgeFEM ArrayPackage and "
                "applies only to source 'edgefem_json'; an .npz artifact has one frequency"
            )
        return self


class PointingConfig(_Strict):
    """Antenna pointing for the link engine (see ``AntennaPointing``).

    ``track`` follows the other terminal, ``nadir`` (space terminals)
    points at the sub-satellite point and ``fixed`` (ground terminals)
    points at ``(boresight_az_deg, boresight_el_deg)``. Without a
    ``pointing`` entry ground terminals track and space terminals point
    at nadir.
    """

    mode: Literal["track", "nadir", "fixed"] = "track"
    boresight_az_deg: float = 0.0
    boresight_el_deg: float = Field(default=90.0, ge=-90.0, le=90.0)


class AntennaEndConfig(_Strict):
    """Antenna configuration for one end of the link (TX or RX)."""

    model: Literal["parametric", "pam"] = "parametric"
    parametric: ParametricAntennaConfig | None = None
    pam: PamAntennaConfig | None = None
    coupling: CouplingConfig | None = None
    pointing: PointingConfig | None = None

    @model_validator(mode="after")
    def _model_has_its_section(self) -> AntennaEndConfig:
        if self.model == "pam" and self.pam is None:
            raise ValueError("antenna model 'pam' needs a 'pam' section")
        unused = "parametric" if self.model == "pam" else "pam"
        if getattr(self, unused) is not None:
            raise ValueError(
                f"antenna model is {self.model!r} but a {unused!r} section is given; "
                f"remove it or change the model"
            )
        return self


class AntennaSection(_Strict):
    """TX and RX antenna configuration pair."""

    tx: AntennaEndConfig
    rx: AntennaEndConfig


class RFStageConfig(_Strict):
    """Configuration for a single RF stage in a cascaded chain."""

    name: str
    gain_db: float
    nf_db: float = Field(ge=0.0)
    iip3_dbm: float | None = None


class RFChainSection(_Strict):
    """RF chain configuration (power, losses, noise, optional cascaded stages).

    With ``stages`` the cascade sets the losses and noise temperature, so
    ``tx_losses_db`` and ``rx_noise_temp_k`` must stay at zero (a run's
    ``config_snapshot.yaml`` writes the zeros out explicitly).
    """

    tx_power_w: float = Field(gt=0.0)
    tx_losses_db: float = 0.0
    rx_noise_temp_k: float = Field(default=0.0, ge=0.0)
    stages: list[RFStageConfig] | None = None

    @model_validator(mode="after")
    def _stages_or_scalars(self) -> RFChainSection:
        if self.stages:
            both = {
                name for name in ("tx_losses_db", "rx_noise_temp_k") if getattr(self, name) != 0.0
            }
            if both:
                raise ValueError(
                    f"rf_chain.stages sets the losses and noise temperature; "
                    f"remove {', '.join(sorted(both))} or the stages"
                )
        return self


class FsplComponent(_Strict):
    """Free-space path loss."""

    type: Literal["fspl"]


class RainComponent(_Strict):
    """ITU-R P.618 rain attenuation.

    ``rain_rate_mm_per_hr`` is R0.01 (the rate exceeded for 0.01 % of an
    average year); without it the P.837-1 ``climate_region`` table gives
    R0.01. ``rain_height_km`` overrides the P.839 latitude model.
    """

    type: Literal["rain", "itur_rain"]
    availability_target: Fraction = 0.99
    rain_rate_mm_per_hr: float | None = Field(default=None, ge=0.0)
    climate_region: ClimateRegion | None = None
    rain_height_km: float | None = Field(default=None, gt=0.0)


class GasComponent(_Strict):
    """ITU-R P.676 Annex 2 gaseous absorption."""

    type: Literal["gas", "itur_gas"]
    water_vapor_density_g_m3: float = Field(default=7.5, ge=0.0)
    pressure_hpa: float = Field(default=1013.25, gt=0.0)
    temperature_k: float = Field(default=288.15, gt=0.0)


class ScintillationComponent(_Strict):
    """ITU-R P.618 tropospheric scintillation."""

    type: Literal["scintillation"]
    availability_target: Fraction = 0.99
    antenna_diameter_m: float = Field(default=1.0, gt=0.0)
    antenna_efficiency: float = Field(default=0.5, gt=0.0, le=1.0)
    wet_refractivity: float = Field(default=50.0, ge=0.0)


PropagationComponentConfig = Annotated[
    FsplComponent | RainComponent | GasComponent | ScintillationComponent,
    Field(discriminator="type"),
]


class PropagationSection(_Strict):
    """Propagation model: the sum of the listed loss components.

    An empty list means free space only.
    """

    model: Literal["composite"] = "composite"
    components: list[PropagationComponentConfig] = []


class AcmPolicyConfig(_Strict):
    """Hysteresis ACM settings."""

    hysteresis_db: float = Field(default=0.5, ge=0.0)
    hold_time_s: float = Field(default=2.0, ge=0.0)


class ModemSection(_Strict):
    """Modem configuration (built-in DVB-S2 ModCod table and ACM policy)."""

    enabled: bool = False
    target_bler: Fraction = 1e-5
    modcod_table: Literal["dvbs2"] = "dvbs2"
    acm_policy: AcmPolicyConfig | None = None


class WorldOpsPolicy(_Strict):
    """Operational policy constraints for world simulation."""

    min_elevation_deg: float = Field(default=10.0, ge=0.0, le=90.0)
    max_scan_deg: float = Field(default=60.0, gt=0.0, le=90.0)


class TleTrajectoryConfig(_Strict):
    """SGP4 propagation of a two-line element set (needs the ``orbit`` extra)."""

    type: Literal["tle"]
    tle_line1: str
    tle_line2: str


class SyntheticTrajectoryConfig(_Strict):
    """Synthetic 5 -> 80 -> 5 degree elevation sweep."""

    type: Literal["synthetic"]


TrajectoryConfig = Annotated[
    TleTrajectoryConfig | SyntheticTrajectoryConfig, Field(discriminator="type")
]


class WorldSection(_Strict):
    """World/mission simulation configuration (time window, trajectory).

    ``opensatcom mission`` refuses to run when ``enabled`` is false.
    Without a ``trajectory`` the synthetic sweep is used.
    """

    enabled: bool = True
    t0_s: float = 0.0
    t1_s: float = 600.0
    dt_s: float = Field(default=1.0, gt=0.0)
    trajectory: TrajectoryConfig | None = None
    ops_policy: WorldOpsPolicy = WorldOpsPolicy()

    @model_validator(mode="after")
    def _window(self) -> WorldSection:
        if self.t1_s <= self.t0_s:
            raise ValueError("world.t1_s must be greater than world.t0_s")
        return self


class ReportsSection(_Strict):
    """Report generation settings."""

    format: Literal["html"] = "html"
    include_plots: bool = True


#: Short trade-parameter names and the config paths they set.
PARAMETER_ALIASES: dict[str, str] = {
    "freq_hz": "scenario.freq_hz",
    "bandwidth_hz": "scenario.bandwidth_hz",
    "data_rate_bps": "scenario.data_rate_bps",
    "required_value": "scenario.required_value",
    "required_ebn0_db": "scenario.required_value",
    "tx_power_w": "rf_chain.tx_power_w",
    "tx_losses_db": "rf_chain.tx_losses_db",
    "rx_noise_temp_k": "rf_chain.rx_noise_temp_k",
    "tx_gain_dbi": "antenna.tx.parametric.gain_dbi",
    "rx_gain_dbi": "antenna.rx.parametric.gain_dbi",
    "elev_deg": "geometry.elev_deg",
    "az_deg": "geometry.az_deg",
}


def resolve_parameter_path(name: str) -> str:
    """Config path a trade parameter sets: its alias target, or itself if dotted.

    Raises
    ------
    ValueError
        If ``name`` is neither an alias nor a dotted path.
    """
    if name in PARAMETER_ALIASES:
        return PARAMETER_ALIASES[name]
    if "." in name and all(name.split(".")):
        return name
    raise ValueError(
        f"unknown trade parameter {name!r}; use one of {', '.join(sorted(PARAMETER_ALIASES))} "
        f"or a dotted config path such as 'antenna.tx.parametric.gain_dbi'"
    )


class TradesSection(_Strict):
    """Trade-study parameter space: name -> ``[low, high]``.

    Names are the aliases in ``opensatcom.trades.batch.PARAMETER_ALIASES``
    (``freq_hz``, ``tx_power_w``, ``elev_deg``, ...) or dotted config paths
    such as ``antenna.tx.parametric.gain_dbi``.
    """

    parameters: dict[str, tuple[float, float]]

    @field_validator("parameters")
    @classmethod
    def _bounds(cls, v: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
        if not v:
            raise ValueError("trades.parameters must name at least one parameter")
        for name, (lo, hi) in v.items():
            resolve_parameter_path(name)
            if not lo < hi:
                raise ValueError(f"trades.parameters.{name}: low {lo} must be below high {hi}")
        return v


class CosineAntennaConfig(_Strict):
    """Configuration for a cosine-rolloff antenna pattern."""

    peak_gain_dbi: float
    theta_3db_deg: float = Field(gt=0.0)
    sidelobe_floor_dbi: float = -20.0


class BeamConfig(_Strict):
    """Configuration for a single beam in a multi-beam payload."""

    beam_id: str
    az_deg: float
    el_deg: float
    tx_power_w: float = Field(gt=0.0)
    antenna: AntennaEndConfig = AntennaEndConfig()
    cosine: CosineAntennaConfig | None = None
    channel: int = Field(default=0, ge=0)
    polarization: Polarization | None = None

    @field_validator("beam_id")
    @classmethod
    def validate_beam_id(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("beam_id must not be empty")
        return v


class PayloadSection(_Strict):
    """Multi-beam payload configuration (beams, grid, beam selection)."""

    beams: list[BeamConfig]
    beam_selection: Literal["max_gain", "nearest"] = "max_gain"
    grid_az_range: tuple[float, float]
    grid_el_range: tuple[float, float]
    grid_step_deg: float = Field(default=1.0, gt=0.0)

    @field_validator("beams")
    @classmethod
    def validate_beams_nonempty(cls, v: list[BeamConfig]) -> list[BeamConfig]:
        if not v:
            raise ValueError("payload.beams must contain at least one beam")
        return v


class ProjectConfig(_Strict):
    """Top-level project configuration combining all sections."""

    project: ProjectSection
    scenario: ScenarioSection
    terminals: TerminalsSection
    antenna: AntennaSection
    rf_chain: RFChainSection
    propagation: PropagationSection = PropagationSection()
    geometry: GeometrySection | None = None
    modem: ModemSection | None = None
    world: WorldSection | None = None
    reports: ReportsSection | None = None
    payload: PayloadSection | None = None
    trades: TradesSection | None = None

    @model_validator(mode="after")
    def _cross_section(self) -> ProjectConfig:
        rf = self.rf_chain
        if (
            self.terminals.rx.system_noise_temp_k is None
            and not rf.stages
            and rf.rx_noise_temp_k <= 0.0
        ):
            raise ValueError(
                "the receive system temperature is unset: give terminals.rx."
                "system_noise_temp_k, rf_chain.rx_noise_temp_k or rf_chain.stages"
            )
        if self.scenario.required_metric == "throughput_mbps" and not (
            self.modem is not None and self.modem.enabled
        ):
            raise ValueError(
                "required_metric 'throughput_mbps' needs a modem: add modem: {enabled: true}"
            )
        ground_end = "rx" if self.scenario.direction == "downlink" else "tx"
        for end in ("tx", "rx"):
            pointing = getattr(self.antenna, end).pointing
            if pointing is None:
                continue
            on_ground = end == ground_end
            if pointing.mode == "nadir" and on_ground:
                raise ValueError(
                    f"antenna.{end} is the ground end of this {self.scenario.direction}: "
                    f"'nadir' pointing applies to the space end only"
                )
            if pointing.mode == "fixed" and not on_ground:
                raise ValueError(
                    f"antenna.{end} is the space end of this {self.scenario.direction}: "
                    f"'fixed' pointing applies to the ground end only (use 'nadir')"
                )
        return self


def load_config(path: str | Path) -> ProjectConfig:
    """Load and validate a YAML config file.

    Parameters
    ----------
    path : str or Path
        Path to the YAML configuration file.

    Returns
    -------
    ProjectConfig
        Validated project configuration.

    Raises
    ------
    pydantic.ValidationError
        If the YAML content fails schema validation, including any key the
        schema does not define.
    """
    with open(path) as f:
        raw = yaml.safe_load(f)
    return ProjectConfig.model_validate(raw)
