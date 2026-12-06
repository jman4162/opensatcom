# I/O & Config

YAML configuration loading, validation, and run artifact management.

## Config Loader

::: opensatcom.io.config_loader
    options:
      members:
        - load_config
        - ProjectConfig
        - ProjectSection
        - ScenarioSection
        - TerminalSection
        - TerminalsSection
        - GeometrySection
        - AntennaSection
        - AntennaEndConfig
        - ParametricAntennaConfig
        - PamAntennaConfig
        - PamTaperConfig
        - PamSteeringConfig
        - PointingConfig
        - CouplingConfig
        - RFChainSection
        - RFStageConfig
        - PropagationSection
        - PropagationComponentConfig
        - FsplComponent
        - RainComponent
        - GasComponent
        - ScintillationComponent
        - ModemSection
        - AcmPolicyConfig
        - WorldSection
        - WorldOpsPolicy
        - SyntheticTrajectoryConfig
        - TleTrajectoryConfig
        - ReportsSection
        - TradesSection
        - resolve_parameter_path
        - PayloadSection
        - BeamConfig
        - CosineAntennaConfig

## Run Context

::: opensatcom.io.workspace.RunContext
