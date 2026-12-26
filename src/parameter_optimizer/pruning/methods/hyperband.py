"""HyperbandPruning: run successive halving with several budgets, so that the rate of elimination need not be chosen."""

from dataclasses import dataclass

from optuna.pruners import BasePruner, HyperbandPruner
from parameter_validator import ParameterValidator

from ..method import PruningMethod, pruning_method_registry


@pruning_method_registry.register("hyperband")
@dataclass(frozen=True, kw_only=True)
class HyperbandPruning(PruningMethod):
    """
    Run successive halving with several budgets, so that the rate of elimination need not be chosen.

    Attributes
    ----------
    min_resource : int
        Fewest steps a trial receives.
    max_resource : int | None
        Most steps a trial receives; None lets Optuna choose.
    reduction_factor : int
        Inverse of the part kept after each round.

    Raises
    ------
    TypeError
        If a field has the wrong type.
    ValueError
        If ``min_resource`` is not positive, ``max_resource`` does not exceed it or ``reduction_factor`` is below 2.
    """

    min_resource: int = 1
    max_resource: int | None = None
    reduction_factor: int = 3

    def __post_init__(self) -> None:
        """Validate the fields."""
        ParameterValidator.require_integers(
            min_resource=self.min_resource,
            max_resource=self.max_resource,
            reduction_factor=self.reduction_factor,
        )
        if self.min_resource < 1:
            raise ValueError(f"min_resource must be positive. got {self.min_resource}")
        if self.max_resource is not None and self.max_resource <= self.min_resource:
            raise ValueError(f"max_resource must exceed min_resource. got {self.max_resource}")
        if self.reduction_factor < 2:
            raise ValueError(f"reduction_factor must be at least 2. got {self.reduction_factor}")

    def build(self) -> BasePruner:
        """
        Create the pruner.

        Returns
        -------
        BasePruner
            New pruner.
        """
        return HyperbandPruner(
            min_resource=self.min_resource,
            max_resource="auto" if self.max_resource is None else self.max_resource,
            reduction_factor=self.reduction_factor,
        )
