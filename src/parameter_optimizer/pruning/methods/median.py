"""MedianPruning: stop a trial that falls behind the median of earlier trials at the same step."""

from dataclasses import dataclass

from optuna.pruners import BasePruner, MedianPruner
from parameter_validator import ParameterValidator

from ..method import PruningMethod, pruning_method_registry


@pruning_method_registry.register("median")
@dataclass(frozen=True, kw_only=True)
class MedianPruning(PruningMethod):
    """
    Stop a trial that falls behind the median of earlier trials at the same step.

    Attributes
    ----------
    startup_trial_count : int
        Trials that always run to completion.
    warmup_step_count : int
        Steps of each trial that are never pruned.
    step_interval : int
        Steps between two checks.

    Raises
    ------
    TypeError
        If a field has the wrong type.
    ValueError
        If ``startup_trial_count`` or ``warmup_step_count`` is negative, or ``step_interval`` is not positive.
    """

    startup_trial_count: int = 5
    warmup_step_count: int = 0
    step_interval: int = 1

    def __post_init__(self) -> None:
        """Validate the fields."""
        ParameterValidator.require_integers(
            startup_trial_count=self.startup_trial_count,
            warmup_step_count=self.warmup_step_count,
            step_interval=self.step_interval,
        )
        if self.startup_trial_count < 0:
            raise ValueError(f"startup_trial_count must not be negative. got {self.startup_trial_count}")
        if self.warmup_step_count < 0:
            raise ValueError(f"warmup_step_count must not be negative. got {self.warmup_step_count}")
        if self.step_interval < 1:
            raise ValueError(f"step_interval must be positive. got {self.step_interval}")

    def build(self) -> BasePruner:
        """
        Create the pruner.

        Returns
        -------
        BasePruner
            New pruner.
        """
        return MedianPruner(self.startup_trial_count, self.warmup_step_count, self.step_interval)
