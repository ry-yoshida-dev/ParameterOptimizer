"""SearchMethodConfig: a search method and its parameters, as written in a config section."""

from dataclasses import dataclass
from typing import override

from ..method_config import MethodConfig
from ..registry import Registry
from .method import SearchMethod, search_method_registry


@dataclass(frozen=True, eq=False, kw_only=True)
class SearchMethodConfig(MethodConfig[SearchMethod]):
    """
    A search method and its parameters, such as ``{method: tpe, parameters: {startup_trial_count: 20}}``.

    Attributes
    ----------
    method : str
        Name in ``search_method_registry``, such as ``grid``, ``tpe`` or ``genetic``.
    parameters : dict[str, object | None]
        Fields of the search method; missing fields take their defaults.
    """

    @classmethod
    @override
    def registry(cls) -> Registry[SearchMethod]:
        """
        Registry the method is looked up in.

        Returns
        -------
        Registry[SearchMethod]
            ``search_method_registry``.
        """
        return search_method_registry
