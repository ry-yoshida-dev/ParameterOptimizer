"""Registry: named dataclass implementations of an interface, so that a configuration can select any of them."""

from collections.abc import Callable, Mapping
from dataclasses import is_dataclass
from typing import cast

from dataclass_initializer import DataclassInitializer
from parameter_validator import ParameterValidator


class Registry[BaseT]:
    """
    Named dataclass implementations of an interface, so that a configuration can select any of them.

    Parameters
    ----------
    base_class : type[object]
        Interface every implementation must derive from.
    key : str
        Key holding the name of the implementation in a configuration, such as ``method``.
    """

    def __init__(self, *, base_class: type[object], key: str) -> None:
        self._base_class: type[object] = base_class
        self._key: str = key
        self._implementations: dict[str, type[BaseT]] = {}

    @property
    def key(self) -> str:
        """
        Key holding the name of the implementation in a definition.

        Returns
        -------
        str
            Name of the key.
        """
        return self._key

    def register[ImplementationT](self, name: str) -> Callable[[type[ImplementationT]], type[ImplementationT]]:
        """
        Create a class decorator that makes a dataclass selectable under a name.

        Parameters
        ----------
        name : str
            Name written in a configuration.

        Returns
        -------
        Callable[[type[ImplementationT]], type[ImplementationT]]
            Decorator returning the class unchanged. It raises ``TypeError`` if the class is not a dataclass deriving
            from the interface, and ``ValueError`` if the name is taken.
        """

        def decorator(implementation: type[ImplementationT]) -> type[ImplementationT]:
            if not is_dataclass(implementation) or not issubclass(implementation, self._base_class):
                raise TypeError(
                    f"{implementation.__name__} must be a dataclass deriving from {self._base_class.__name__}."
                )
            if name in self._implementations:
                raise ValueError(f"{self._key} {name} is already registered.")
            self._implementations[name] = cast("type[BaseT]", implementation)
            return implementation

        return decorator

    def build(self, name: str, fields: Mapping[str, object]) -> BaseT:
        """
        Create the implementation registered under a name.

        Parameters
        ----------
        name : str
            Name of the implementation.
        fields : Mapping[str, object]
            Fields of the implementation; missing fields take their defaults.

        Returns
        -------
        BaseT
            New implementation.

        Raises
        ------
        TypeError
            If ``name`` is not a string or a field has the wrong type.
        ValueError
            If the name is unknown, or a field is unknown or rejected by the implementation.
        """
        ParameterValidator.require_instances(str, **{self._key: name})
        if name not in self._implementations:
            raise ValueError(f"Unknown {self._key} {name}. Registered: {sorted(self._implementations)}")
        return DataclassInitializer.build(self._implementations[name], dict(fields))

    def name_of(self, implementation: type[object]) -> str:
        """
        Find the name an implementation is registered under.

        Parameters
        ----------
        implementation : type[object]
            Registered class.

        Returns
        -------
        str
            Name written in a configuration.

        Raises
        ------
        ValueError
            If the class is not registered.
        """
        for name, registered in self._implementations.items():
            if registered is implementation:
                return name
        raise ValueError(f"{implementation.__name__} is not registered as a {self._key}.")
