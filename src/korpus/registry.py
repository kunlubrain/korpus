"""Registry and factory for korpus data sources."""

import datetime as dt
import inspect
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, TypeAlias, TypeVar, overload

from korpus.base import DataSource
from korpus.exceptions import KorpusError
from korpus.models import Document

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


def _close_source(source: DataSource) -> None:
    """Close ``source`` if it defines a callable ``close`` method."""
    close_fn = getattr(source, "close", None)
    if callable(close_fn):
        close_fn()


def stream(
    source_name: str,
    query: str | None = None,
    *,
    paged: bool = False,
    since: str | dt.date | None = None,
    language: str | None = None,
    limit: int | None = None,
    search: str | None = None,
    include_authors: bool = False,
    source_kwargs: Mapping[str, Any] | None = None,
    registry: SourceRegistry | None = None,
    **kwargs: Any,
) -> Iterator[Document]:
    """Instantiate a registered source and lazily stream its documents.

    Args:
        source_name: Name of the registered source (e.g. ``"arxiv"`` or ``"openalex"``).
        query: Optional search or filter query passed to ``source.stream()``.
        paged: When ``False`` (default), populate ``body`` and leave ``pages=None``.
            When ``True``, populate ``pages`` as ``list[str]`` and leave ``body=None``.
        since: Optional inclusive lower-bound publication date in ``YYYY-MM-DD``
            ISO format (or a :class:`datetime.date`).
        language: Optional ISO language code (e.g. ``"en"``) to filter documents
            when supported by the source.
        limit: Maximum number of documents to yield, or ``None`` for no limit.
        search: Optional search query string (e.g. ``"thalamus memory"``).
        include_authors: When ``True``, populate ``Document.authors`` if available;
            when ``False`` (default), leave ``Document.authors`` empty.
        source_kwargs: Optional keyword arguments forwarded to source instantiation
            (for example ``{"mailto": "you@example.org"}``).
        registry: Optional :class:`SourceRegistry` to resolve ``source_name`` from.
            Defaults to the global registry via :func:`get_source`.
        **kwargs: Additional source-specific keyword arguments forwarded to
            ``source.stream()``.

    Returns:
        A lazy :class:`~collections.abc.Iterator` yielding
        :class:`~korpus.models.Document` instances. Closes the underlying source
        (when it implements ``close()``) once iteration completes or is closed.
    """
    if source_kwargs is None:
        resolved_source_kwargs: dict[str, Any] = {}
    elif isinstance(source_kwargs, Mapping):
        resolved_source_kwargs = dict(source_kwargs)
    else:
        raise TypeError(
            f"source_kwargs must be a mapping or None, got {type(source_kwargs).__name__!r}."
        )

    source = (
        get_source(source_name, **resolved_source_kwargs)
        if registry is None
        else registry.get_source(source_name, **resolved_source_kwargs)
    )
    stream_kwargs: dict[str, Any] = dict(kwargs)
    try:
        accepted_params: set[str] = set(inspect.signature(source.stream).parameters)
    except (TypeError, ValueError):
        accepted_params = set()

    for param_name, value, default in (
        ("since", since, None),
        ("language", language, None),
        ("search", search, None),
        ("include_authors", include_authors, False),
    ):
        if param_name in accepted_params or value is not default:
            stream_kwargs[param_name] = value

    try:
        iterator = source.stream(query, paged=paged, limit=limit, **stream_kwargs)
    except BaseException:
        _close_source(source)
        raise

    def _iterate() -> Iterator[Document]:
        try:
            yield from iterator
        finally:
            _close_source(source)

    return _iterate()


__all__ = [
    "SourceFactory",
    "SourceRegistry",
    "UnknownSourceError",
    "default_registry",
    "get_source",
    "list_sources",
    "register_source",
    "stream",
]
