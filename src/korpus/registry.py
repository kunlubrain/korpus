"""Registry and factory for korpus data sources."""

import inspect
from collections.abc import Callable, Sequence
from typing import Any, TypeAlias, TypeVar, overload

from korpus.base import DataSource
from korpus.exceptions import KorpusError

SourceFactory: TypeAlias = type[DataSource] | Callable[..., DataSource]
_SourceT = TypeVar("_SourceT", bound=SourceFactory)


class UnknownSourceError(KorpusError, KeyError):
    """Raised when resolving a data source name that is not registered."""

    def __init__(self, name: str, available: Sequence[str] = ()) -> None:
        self.name = name
        self.available = tuple(available)
        if self.available:
            available_str = ", ".join(self.available)
            message = f"Unknown data source {name!r}. Available sources: {available_str}."
        else:
            message = f"Unknown data source {name!r}. No sources are currently registered."
        super().__init__(message)

    def __str__(self) -> str:
        return str(self.args[0])


def _normalize_source_name(name: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"Source name must be a str, got {type(name).__name__!r}.")
    normalized = name.strip()
    if not normalized:
        raise ValueError("Source name must be a non-empty string.")
    return normalized


def _validate_source_factory(candidate: object) -> None:
    if isinstance(candidate, type):
        if not issubclass(candidate, DataSource):
            raise TypeError(f"Registered class {candidate.__name__!r} must subclass DataSource.")
        if inspect.isabstract(candidate):
            raise TypeError(
                f"Registered class {candidate.__name__!r} is abstract and cannot be instantiated."
            )
        return
    if not callable(candidate):
        raise TypeError(
            "Registered source must be a DataSource subclass or callable factory, "
            f"got {type(candidate).__name__!r}."
        )


class SourceRegistry:
    """Registry mapping source names to :class:`~korpus.base.DataSource` factories."""

    def __init__(self) -> None:
        self._sources: dict[str, SourceFactory] = {}

    @overload
    def register_source(
        self,
        name: str,
        source: _SourceT,
        *,
        overwrite: bool = False,
    ) -> _SourceT: ...

    @overload
    def register_source(
        self,
        name: str,
        source: None = None,
        *,
        overwrite: bool = False,
    ) -> Callable[[_SourceT], _SourceT]: ...

    def register_source(
        self,
        name: str,
        source: _SourceT | None = None,
        *,
        overwrite: bool = False,
    ) -> _SourceT | Callable[[_SourceT], _SourceT]:
        """Register a :class:`~korpus.base.DataSource` class or factory under ``name``.

        Supports both direct calls (``registry.register_source("news", NewsSource)``)
        and decorator usage (``@registry.register_source("news")``).
        """
        normalized_name = _normalize_source_name(name)

        def _register(candidate: _SourceT) -> _SourceT:
            _validate_source_factory(candidate)
            if not overwrite and normalized_name in self._sources:
                raise ValueError(f"Source {normalized_name!r} is already registered.")
            self._sources[normalized_name] = candidate
            return candidate

        if source is None:
            return _register
        return _register(source)

    def get_source(self, name: str, **kwargs: Any) -> DataSource:
        """Instantiate and return the registered source named ``name``."""
        if not isinstance(name, str):
            raise TypeError(f"Source name must be a str, got {type(name).__name__!r}.")
        lookup_name = name.strip()
        factory = self._sources.get(lookup_name)
        if factory is None:
            raise UnknownSourceError(name, available=self.list_sources())
        instance = factory(**kwargs)
        if not isinstance(instance, DataSource):
            raise TypeError(
                f"Factory for source {lookup_name!r} returned {type(instance).__name__!r}, "
                "expected a DataSource instance."
            )
        return instance

    def list_sources(self) -> list[str]:
        """Return a sorted list of all registered source names."""
        return sorted(self._sources)

    def unregister_source(self, name: str) -> None:
        """Remove ``name`` from the registry, raising :class:`UnknownSourceError` if absent."""
        if not isinstance(name, str):
            raise TypeError(f"Source name must be a str, got {type(name).__name__!r}.")
        lookup_name = name.strip()
        if lookup_name not in self._sources:
            raise UnknownSourceError(name, available=self.list_sources())
        del self._sources[lookup_name]

    def clear(self) -> None:
        """Remove all registered sources from the registry."""
        self._sources.clear()

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str):
            return False
        stripped = name.strip()
        return bool(stripped) and stripped in self._sources

    def __len__(self) -> int:
        return len(self._sources)


default_registry = SourceRegistry()


@overload
def register_source(
    name: str,
    source: _SourceT,
    *,
    overwrite: bool = False,
) -> _SourceT: ...


@overload
def register_source(
    name: str,
    source: None = None,
    *,
    overwrite: bool = False,
) -> Callable[[_SourceT], _SourceT]: ...


def register_source(
    name: str,
    source: _SourceT | None = None,
    *,
    overwrite: bool = False,
) -> _SourceT | Callable[[_SourceT], _SourceT]:
    """Register a data source in the default global registry."""
    if source is None:
        return default_registry.register_source(name, overwrite=overwrite)
    return default_registry.register_source(name, source, overwrite=overwrite)


def get_source(name: str, **kwargs: Any) -> DataSource:
    """Instantiate a registered data source from the default global registry."""
    return default_registry.get_source(name, **kwargs)


def list_sources() -> list[str]:
    """List source names registered in the default global registry."""
    return default_registry.list_sources()


__all__ = [
    "SourceFactory",
    "SourceRegistry",
    "UnknownSourceError",
    "default_registry",
    "get_source",
    "list_sources",
    "register_source",
]
