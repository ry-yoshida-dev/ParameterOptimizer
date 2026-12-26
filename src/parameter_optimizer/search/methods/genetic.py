"""GeneticSearch: genetic algorithm (NSGA-II) that also handles ``categorical`` parameters; needs many trials."""

from dataclasses import dataclass

from optuna.samplers import BaseSampler, NSGAIISampler
from parameter_validator import ParameterValidator

from ..method import SearchMethod, search_method_registry
from ..space import SearchSpace


@search_method_registry.register("genetic")
@dataclass(frozen=True, kw_only=True)
class GeneticSearch(SearchMethod):
    """
    Genetic algorithm (NSGA-II) that also handles ``categorical`` parameters; needs many trials.

    Attributes
    ----------
    population_size : int
        Size of each generation.
    mutation_probability : float | None
        Probability of mutating a parameter; None follows Optuna.
    crossover_probability : float
        Probability of crossing two parents.
    swapping_probability : float
        Probability of swapping each parameter during a crossover.

    Raises
    ------
    TypeError
        If a field has the wrong type.
    ValueError
        If ``population_size`` is below 2 or a probability is outside [0, 1].
    """

    population_size: int = 50
    mutation_probability: float | None = None
    crossover_probability: float = 0.9
    swapping_probability: float = 0.5

    def __post_init__(self) -> None:
        """Validate the fields."""
        ParameterValidator.require_integers(population_size=self.population_size)
        probabilities: dict[str, float] = {
            "crossover_probability": self.crossover_probability,
            "swapping_probability": self.swapping_probability,
        }
        if self.mutation_probability is not None:
            probabilities["mutation_probability"] = self.mutation_probability
        ParameterValidator.require_finite_numbers(**probabilities)
        if self.population_size < 2:
            raise ValueError(f"population_size must be at least 2. got {self.population_size}")
        for name, probability in probabilities.items():
            if not 0.0 <= probability <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]. got {probability}")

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
        return NSGAIISampler(
            population_size=self.population_size,
            mutation_prob=self.mutation_probability,
            crossover_prob=self.crossover_probability,
            swapping_prob=self.swapping_probability,
            seed=seed,
        )
