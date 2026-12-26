"""OptimizerSettings: how an optimization runs, independent of what is being tuned."""

from collections.abc import Mapping
from dataclasses import dataclass, field

from dataclass_initializer import DataclassInitializer
from omegaconf import DictConfig
from parameter_validator import MAX_SEED, ParameterValidator

from .objective import ObjectiveSettings
from .pruning import PruningMethodConfig
from .search import SearchMethodConfig


@dataclass(frozen=True, kw_only=True)
class OptimizerSettings:
    """
    How an optimization runs, independent of what is being tuned.

    Builds from a config section through DataclassInitializer or DictConfigHandler; see the presets in ``config/``.

    Attributes
    ----------
    objectives : dict[str, ObjectiveSettings]
        How each objective value is optimized, keyed by the name the objective returns it under. Several objectives
        produce a Pareto front.
    search_method : SearchMethodConfig
        Algorithm deciding which parameter combinations are tried.
    n_trials : int | None
        Maximum number of trials in this run; None means no limit, which requires a timeout unless the search method
        ends by itself.
    timeout_seconds : float | None
        Time after which no new trial starts; None means no limit.
    pruning_method : PruningMethodConfig
        Rule stopping unpromising trials early.
    seed : int | None
        Search seed; None means a non-reproducible run. A search method with a fixed order ignores it.
    n_jobs : int
        Trials running in parallel threads; -1 uses one thread per CPU.
    study_name : str | None
        Name of the study, required with a storage.
    storage_url : str | None
        Database URL such as ``sqlite:///study.db``; an existing study of the same name is resumed. Any other Optuna
        storage is passed to ``ParameterOptimizer`` instead.
    resume_ignored_paths : list[str]
        Dotted paths of the base configuration that may change between the runs of a study, such as an output
        directory. They must not affect the objective.
    is_probing_enabled : bool
        Whether candidates and bounds are checked at construction. Disable it only for a constraint across parameters
        that no candidate or bound satisfies, as other mistakes then surface at the first trial that samples them.

    Raises
    ------
    TypeError
        If a field has the wrong type.
    ValueError
        If ``objectives`` is empty, ``n_trials`` is not positive, ``timeout_seconds`` is not positive and finite,
        ``seed`` is outside what Optuna accepts, ``n_jobs`` is neither positive nor -1, ``storage_url`` lacks a
        ``study_name``, a pruning rule is used with several objectives, or a search method that does not end by itself
        has neither ``n_trials`` nor ``timeout_seconds``.
    """

    objectives: dict[str, ObjectiveSettings]
    search_method: SearchMethodConfig
    n_trials: int | None = None
    timeout_seconds: float | None = None
    pruning_method: PruningMethodConfig = field(default_factory=lambda: PruningMethodConfig(method="none"))
    seed: int | None = None
    n_jobs: int = 1
    study_name: str | None = None
    storage_url: str | None = None
    resume_ignored_paths: list[str] = field(default_factory=list[str])
    is_probing_enabled: bool = True

    def __post_init__(self) -> None:
        """Validate the fields."""
        ParameterValidator.require_instances(dict, objectives=self.objectives)
        ParameterValidator.require_instances(SearchMethodConfig, search_method=self.search_method)
        ParameterValidator.require_instances(PruningMethodConfig, pruning_method=self.pruning_method)
        ParameterValidator.require_integers(n_trials=self.n_trials)
        ParameterValidator.require_seeds(seed=self.seed)
        ParameterValidator.require_job_counts(n_jobs=self.n_jobs)
        ParameterValidator.require_booleans(is_probing_enabled=self.is_probing_enabled)
        for name, objective in self.objectives.items():
            ParameterValidator.require_instances(str, objective_name=name)
            ParameterValidator.require_instances(ObjectiveSettings, **{name: objective})
        if not self.objectives:
            raise ValueError("objectives must hold at least one objective.")
        if self.n_trials is not None and self.n_trials <= 0:
            raise ValueError(f"n_trials must be positive. got {self.n_trials}")
        if self.timeout_seconds is not None:
            ParameterValidator.require_finite_numbers(timeout_seconds=self.timeout_seconds)
            if self.timeout_seconds <= 0.0:
                raise ValueError(f"timeout_seconds must be positive. got {self.timeout_seconds}")
        if self.n_jobs < -1:
            raise ValueError(f"n_jobs must be positive or -1. got {self.n_jobs}")
        if self.storage_url is not None and self.study_name is None:
            raise ValueError("study_name is required with storage_url, otherwise the study cannot be resumed.")
        if len(self.objectives) > 1 and self.pruning_method.build().is_stopping_trials:
            raise ValueError("Optuna cannot prune trials with several objectives.")
        is_unbounded: bool = self.n_trials is None and self.timeout_seconds is None
        if is_unbounded and not self.search_method.build().is_self_terminating:
            raise ValueError(f"{self.search_method.method} requires n_trials or timeout_seconds.")

    @classmethod
    def from_config(cls, config: DictConfig | Mapping[str, object]) -> "OptimizerSettings":
        """
        Read settings from a config section.

        Parameters
        ----------
        config : DictConfig | Mapping[str, object]
            Fields of the settings, as in the presets of ``config/settings/``.

        Returns
        -------
        OptimizerSettings
            Validated settings.

        Raises
        ------
        TypeError
            If a field has the wrong type.
        ValueError
            If a field is missing, unknown or rejected.
        """
        return DataclassInitializer.build(cls, config)

    def seed_after(self, trial_count: int) -> int | None:
        """
        Seed of a run that continues a study, because the same seed would repeat the values of the earlier run.

        Parameters
        ----------
        trial_count : int
            Number of trials the study already holds.

        Returns
        -------
        int | None
            Seed offset by ``trial_count``, or None for a non-reproducible run.
        """
        return None if self.seed is None else (self.seed + trial_count) % (MAX_SEED + 1)
