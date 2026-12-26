"""TpeSearch: Bayesian optimization with a Tree-structured Parzen Estimator; a robust default for mixed parameters."""

from dataclasses import dataclass

from optuna.samplers import BaseSampler, TPESampler
from parameter_validator import ParameterValidator

from ..method import SearchMethod, search_method_registry
from ..space import SearchSpace


@search_method_registry.register("tpe")
@dataclass(frozen=True, kw_only=True)
class TpeSearch(SearchMethod):
    """
    Bayesian optimization with a Tree-structured Parzen Estimator; a robust default for mixed parameters.

    Attributes
    ----------
    startup_trial_count : int
        Random trials before the estimator is used.
    candidate_count : int
        Candidates the estimator compares for each trial.
    is_multivariate : bool | None
        Whether parameters are modeled jointly; None follows Optuna.
    is_grouped : bool
        Whether parameters that appear together are modeled as a group; requires ``is_multivariate``.
    is_constant_liar : bool
        Whether running trials count as bad values, which keeps parallel workers apart.

    Raises
    ------
    TypeError
        If a field has the wrong type.
    ValueError
        If ``startup_trial_count`` is negative, ``candidate_count`` is not positive, or ``is_grouped`` is set
        without ``is_multivariate``.
    """

    startup_trial_count: int = 10
    candidate_count: int = 24
    is_multivariate: bool | None = None
    is_grouped: bool = False
    is_constant_liar: bool = True

    def __post_init__(self) -> None:
        """Validate the fields."""
        ParameterValidator.require_integers(
            startup_trial_count=self.startup_trial_count,
            candidate_count=self.candidate_count,
        )
        ParameterValidator.require_booleans(is_grouped=self.is_grouped, is_constant_liar=self.is_constant_liar)
        if self.is_multivariate is not None:
            ParameterValidator.require_booleans(is_multivariate=self.is_multivariate)
        if self.startup_trial_count < 0:
            raise ValueError(f"startup_trial_count must not be negative. got {self.startup_trial_count}")
        if self.candidate_count < 1:
            raise ValueError(f"candidate_count must be positive. got {self.candidate_count}")
        if self.is_grouped and not self.is_multivariate:
            raise ValueError("is_grouped requires is_multivariate.")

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
        return TPESampler(
            n_startup_trials=self.startup_trial_count,
            n_ei_candidates=self.candidate_count,
            multivariate=self.is_multivariate,
            group=self.is_grouped,
            constant_liar=self.is_constant_liar,
            seed=seed,
        )
