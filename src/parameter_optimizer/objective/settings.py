"""ObjectiveSettings: how one named objective value is optimized."""

from dataclasses import dataclass

from parameter_validator import ParameterValidator

from .direction import Direction


@dataclass(frozen=True, kw_only=True)
class ObjectiveSettings:
    """
    How one named objective value is optimized.

    Attributes
    ----------
    direction : Direction
        Whether the value is minimized or maximized.

    Raises
    ------
    TypeError
        If ``direction`` is not a ``Direction``.
    """

    direction: Direction

    def __post_init__(self) -> None:
        """Validate the fields."""
        ParameterValidator.require_instances(Direction, direction=self.direction)
