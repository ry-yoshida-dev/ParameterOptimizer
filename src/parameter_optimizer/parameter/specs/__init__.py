"""Concrete search definitions of one parameter, implementing `ParameterSpec`."""

from .categorical import CategoricalSpec
from .float import FloatSpec
from .int import IntSpec

__all__ = [
    "CategoricalSpec",
    "FloatSpec",
    "IntSpec",
]
