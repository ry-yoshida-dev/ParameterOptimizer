"""MethodConfig: an implementation registered in a ``Registry`` and its parameters, as written in a config section."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Self, override

from parameter_validator import ParameterValidator

from .registry import Registry


@dataclass(frozen=True, eq=False, kw_only=True)
class MethodConfig[ImplementationT](ABC):
    """
    An implementation registered in a ``Registry`` and its parameters, as written in a config section.

    Builds from a section such as ``{method: tpe, parameters: {startup_trial_count: 20}}`` through
    DataclassInitializer or DictConfigHandler. The parameters are validated on construction, and two configs are equal
    when they build equal implementations.

    Attributes
    ----------
    method : str
        Name the implementation is registered under.
    parameters : dict[str, object | None]
        Fields of the implementation; missing fields take their defaults.

    Raises
    ------
    TypeError
        If ``method`` is not a string or a parameter has the wrong type.
    ValueError
        If ``method`` is not registered, or a parameter is unknown or rejected by the implementation.
    """

    method: str
    parameters: dict[str, object | None] = field(default_factory=dict[str, object | None])

    def __post_init__(self) -> None:
        """Validate the fields."""
        ParameterValidator.require_instances(str, method=self.method)
        ParameterValidator.require_instances(dict, parameters=self.parameters)
        self.build()

    @override
    def __eq__(self, other: object) -> bool:
        """Compare by the implementations the configs build."""
        if type(other) is not type(self):
            return NotImplemented
        return self.build() == other.build()

    @classmethod
    @abstractmethod
    def registry(cls) -> Registry[ImplementationT]:
        """
        Registry the method is looked up in.

        Returns
        -------
        Registry[ImplementationT]
            Registry of the implementations.
        """

    @classmethod
    def from_method(cls, implementation: ImplementationT) -> Self:
        """
        Describe a built implementation as a config.

        Parameters
        ----------
        implementation : ImplementationT
            Registered dataclass implementation.

        Returns
        -------
        Self
            Config that builds an equal implementation.

        Raises
        ------
        TypeError
            If ``implementation`` is not a dataclass instance.
        ValueError
            If the class of ``implementation`` is not registered.
        """
        if not is_dataclass(implementation) or isinstance(implementation, type):
            raise TypeError(f"Expected a dataclass instance. got {implementation!r}")
        parameters: dict[str, object | None] = {
            item.name: getattr(implementation, item.name) for item in fields(implementation) if item.init
        }
        return cls(method=cls.registry().name_of(type(implementation)), parameters=parameters)

    def build(self) -> ImplementationT:
        """
        Build the implementation.

        Returns
        -------
        ImplementationT
            New implementation.
        """
        return self.registry().build(self.method, self.parameters)
