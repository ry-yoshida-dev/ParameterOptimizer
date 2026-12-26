"""SuccessiveHalvingPruning: repeatedly keep only the better part of the trials and give them more steps."""

from dataclasses import dataclass

from optuna.pruners import BasePruner, SuccessiveHalvingPruner
from parameter_validator import ParameterValidator

from ..method import PruningMethod, pruning_method_registry


@pruning_method_registry.register("successive_halving")
@dataclass(frozen=True, kw_only=True)
class SuccessiveHalvingPruning(PruningMethod):
    """
    Repeatedly keep only the better part of the trials and give them more steps.

    Attributes
    ----------
    min_resource : int | None
        Steps of the first round; None lets Optuna choose.
    reduction_factor : int
        Inverse of the part kept after each round.
    min_early_stopping_rate : int
        Rounds skipped before the first check.

    Raises
    ------
    TypeError
        If a field has the wrong type.
    ValueError
        If ``min_resource`` is not positive, ``reduction_factor`` is below 2 or ``min_early_stopping_rate`` is negative.
    """

    min_resource: int | None = None
    reduction_factor: int = 4
    min_early_stopping_rate: int = 0

    def __post_init__(self) -> None:
        """Validate the fields."""
        ParameterValidator.require_integers(
            min_resource=self.min_resource,
            reduction_factor=self.reduction_factor,
            min_early_stopping_rate=self.min_early_stopping_rate,
        )
        if self.min_resource is not None and self.min_resource < 1:
            raise ValueError(f"min_resource must be positive. got {self.min_resource}")
        if self.reduction_factor < 2:
            raise ValueError(f"reduction_factor must be at least 2. got {self.reduction_factor}")
        if self.min_early_stopping_rate < 0:
            raise ValueError(f"min_early_stopping_rate must not be negative. got {self.min_early_stopping_rate}")

    def build(self) -> BasePruner:
        """
        Create the pruner.

        Returns
        -------
        BasePruner
            New pruner.
        """
        return SuccessiveHalvingPruner(
            min_resource="auto" if self.min_resource is None else self.min_resource,
            reduction_factor=self.reduction_factor,
            min_early_stopping_rate=self.min_early_stopping_rate,
        )
