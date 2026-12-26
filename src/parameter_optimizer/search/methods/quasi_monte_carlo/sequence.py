"""QuasiMonteCarloSequence: low-discrepancy sequence of a quasi-Monte Carlo search."""

from enum import Enum


class QuasiMonteCarloSequence(Enum):
    """
    Low-discrepancy sequence of a quasi-Monte Carlo search.

    Attributes
    ----------
    SOBOL : str
        Sobol sequence.
    HALTON : str
        Halton sequence.
    """

    SOBOL = "sobol"
    HALTON = "halton"
