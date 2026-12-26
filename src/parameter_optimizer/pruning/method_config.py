"""PruningMethodConfig: a pruning method and its parameters, as written in a config section."""

from dataclasses import dataclass
from typing import override

from ..method_config import MethodConfig
from ..registry import Registry
from .method import PruningMethod, pruning_method_registry


@dataclass(frozen=True, eq=False, kw_only=True)
class PruningMethodConfig(MethodConfig[PruningMethod]):
    """
    A pruning method and its parameters, such as ``{method: median, parameters: {warmup_step_count: 5}}``.

    Attributes
    ----------
    method : str
        Name in ``pruning_method_registry``, such as ``none``, ``median`` or ``hyperband``.
    parameters : dict[str, object | None]
        Fields of the pruning method; missing fields take their defaults.
    """

    @classmethod
    @override
    def registry(cls) -> Registry[PruningMethod]:
        """
        Registry the method is looked up in.

        Returns
        -------
        Registry[PruningMethod]
            ``pruning_method_registry``.
        """
        return pruning_method_registry
