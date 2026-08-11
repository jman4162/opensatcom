"""Antenna models for OpenSatCom."""

from opensatcom.antenna.cosine import CosineRolloffAntenna
from opensatcom.antenna.coupling import CouplingAwareAntenna
from opensatcom.antenna.edgefem_json_loader import load_array_package
from opensatcom.antenna.pam import PamArrayAntenna
from opensatcom.antenna.parametric import ParametricAntenna

__all__ = [
    "CosineRolloffAntenna",
    "CouplingAwareAntenna",
    "PamArrayAntenna",
    "load_array_package",
    "ParametricAntenna",
]
