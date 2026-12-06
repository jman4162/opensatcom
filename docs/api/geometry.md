# Geometry

Geometric calculations for satellite-terminal links: slant range, elevation,
WGS84 frames and the TEME to Earth-fixed rotation used for SGP4 states.

::: opensatcom.geometry.slant
    options:
      members:
        - slant_range_m
        - elevation_deg

## Frames

::: opensatcom.geometry.frames
    options:
      members:
        - geodetic_to_ecef
        - ecef_to_enu
        - look_angles
        - julian_date
        - gmst_rad
        - teme_to_ecef
