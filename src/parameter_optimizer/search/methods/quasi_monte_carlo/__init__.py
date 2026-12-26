"""Quasi-Monte Carlo search, covering the space evenly with a low-discrepancy sequence."""

from .method import QuasiMonteCarloSearch
from .sequence import QuasiMonteCarloSequence

__all__ = [
    "QuasiMonteCarloSearch",
    "QuasiMonteCarloSequence",
]
