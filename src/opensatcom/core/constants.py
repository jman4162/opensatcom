"""Physical constants used throughout OpenSatCom.

All constants are in SI units.

.. list-table:: Constants
   :header-rows: 1

   * - Name
     - Value
     - Unit
   * - ``SPEED_OF_LIGHT_MPS``
     - 299 792 458
     - m/s
   * - ``BOLTZMANN_DBW_PER_K_HZ``
     - -228.6
     - dBW/(K Hz)
   * - ``EARTH_RADIUS_M``
     - 6 371 000
     - m
   * - ``WGS84_A_M``
     - 6 378 137
     - m
   * - ``WGS84_F``
     - 1 / 298.257223563
     - --
   * - ``EARTH_ROTATION_RAD_S``
     - 7.292115146706979e-5
     - rad/s
"""

from __future__ import annotations

SPEED_OF_LIGHT_MPS: float = 299_792_458.0
"""Speed of light in vacuum (m/s)."""

BOLTZMANN_DBW_PER_K_HZ: float = -228.6
"""Boltzmann constant in dBW/(K*Hz)."""

EARTH_RADIUS_M: float = 6_371_000.0
"""Mean Earth radius (m)."""

WGS84_A_M: float = 6_378_137.0
"""WGS84 semi-major axis (m)."""

WGS84_F: float = 1.0 / 298.257223563
"""WGS84 flattening."""

EARTH_ROTATION_RAD_S: float = 7.292115146706979e-5
"""Earth rotation rate used for TEME to Earth-fixed velocity (rad/s)."""
