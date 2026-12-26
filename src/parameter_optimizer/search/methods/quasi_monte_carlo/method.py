"""QuasiMonteCarloSearch: cover the space evenly with a low-discrepancy sequence."""

from dataclasses import dataclass
from typing import ClassVar

from optuna.samplers import BaseSampler, QMCSampler
from parameter_validator import ParameterValidator

from ...method import SearchMethod, search_method_registry
from ...space import SearchSpace
from .sequence import QuasiMonteCarloSequence


@search_method_registry.register("quasi_monte_carlo")
@dataclass(frozen=True, kw_only=True)
class QuasiMonteCarloSearch(SearchMethod):
    """
    Cover the space evenly with a low-discrepancy sequence.

    Attributes
    ----------
    sequence : QuasiMonteCarloSequence
        Low-discrepancy sequence.
    is_scrambled : bool
        Whether the sequence is scrambled.

    Raises
    ------
    TypeError
        If a field has the wrong type.
    """

    required_modules: ClassVar[tuple[str, ...]] = ("scipy",)
    extra: ClassVar[str | None] = "quasi-monte-carlo"

    sequence: QuasiMonteCarloSequence = QuasiMonteCarloSequence.SOBOL
    is_scrambled: bool = False

    def __post_init__(self) -> None:
        """Validate the fields."""
        ParameterValidator.require_instances(QuasiMonteCarloSequence, sequence=self.sequence)
        ParameterValidator.require_booleans(is_scrambled=self.is_scrambled)

    def build_sampler(self, search_space: SearchSpace, seed: int | None) -> BaseSampler:
        """
        Create the sampler of this method.

        Parameters
        ----------
        search_space : SearchSpace
            Search space to explore.
        seed : int | None
            Random seed, or None for a non-reproducible run.

        Returns
        -------
        BaseSampler
            New sampler.
        """
        return QMCSampler(qmc_type=self.sequence.value, scramble=self.is_scrambled, seed=seed)
