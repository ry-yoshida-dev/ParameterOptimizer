"""How a plain configuration becomes the object an objective receives."""

from .dataclass import DataclassBuilder
from .protocol import ConfigBuilder

__all__ = [
    "ConfigBuilder",
    "DataclassBuilder",
]
