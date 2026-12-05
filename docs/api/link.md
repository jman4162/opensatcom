# Link Engine

Snapshot link budget evaluation — the central API that computes EIRP, G/T, C/N0, Eb/N0, and margin.

::: opensatcom.link.engine.DefaultLinkEngine

## Link Geometry

Look angles from terminal positions, and each antenna's angles in its own
frame (see [`AntennaPointing`][opensatcom.core.models.AntennaPointing]).

::: opensatcom.link.geometry
    options:
      members:
        - terminal_look_angles
        - antenna_angles
        - off_nadir_deg
        - ground_terminal
        - space_terminal
