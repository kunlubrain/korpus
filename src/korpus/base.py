"""Abstract base classes for korpus data sources."""

import datetime as dt
import re
from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any, ClassVar, Never

from korpus.models import Document

_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


class DataSource(ABC):
    """Abstract interface implemented by all korpus data sources.

    Every data source exposes a single :meth:`stream` method that yields
    :class:`~korpus.models.Document` instances (or domain-specific subclasses).

    Implementations must preserve consistent ``paged`` semantics:

    - ``paged=False``: yield documents with ``body`` populated (when text is
      available) and ``pages=None``.
    - ``paged=True``: yield documents with ``pages`` populated as ``list[str]``
      (when text is available) and ``body=None``.
    """

    name: ClassVar[str] = ""

    @abstractmethod
    def stream(
        self,
        query: str | None = None,
        *,
        paged: bool = False,
        since: str | dt.date | None = None,
        language: str | None = None,
        limit: int | None = None,
        search: str | None = None,
        include_authors: bool = False,
        **kwargs: Any,
    ) -> Iterator[Document]:
        """Stream documents matching ``query`` from the data source.

        Args:
            query: Optional search or filter query supported by the source.
            paged: Controls text representation on yielded documents. When
                ``False`` (default), populate ``body`` (when text is available)
                and leave ``pages=None``. When ``True``, populate ``pages``
                (when text is available) and leave ``body=None``.
            since: Optional inclusive lower-bound publication date in
                ``YYYY-MM-DD`` ISO format (or a :class:`datetime.date`). Sources
                without date-filtering support (or in a mode that cannot filter
                by date) must validate ``since`` via :meth:`parse_since` and
                return an empty iterator (:meth:`empty_stream`) when a date is
                provided.
            language: Optional ISO language code (e.g. ``"en"``) to filter
                documents by language when supported by the source. Sources
                without language filtering ignore ``language`` and return all
                matching documents.
            limit: Maximum number of documents to yield after any client-side
                filtering, or ``None`` for no explicit limit. ``0`` yields no
                documents without fetching upstream records.
            search: Optional search query string (e.g. ``"thalamus memory"``).
                Sources without native search support fetch documents and apply
                case-insensitive ``re.search`` filtering against ``body`` or
                ``pages`` via :func:`~korpus.text.filter_documents_by_search`.
            include_authors: When ``True``, populate ``Document.authors`` if
                available from the source; when ``False`` (default), leave
                ``Document.authors`` empty.
            **kwargs: Additional source-specific streaming options.

        Yields:
            :class:`~korpus.models.Document` instances (or subclasses).
        """

    @staticmethod
    def empty_stream() -> Iterator[Never]:
        """Return an empty iterator for unsupported filter fallbacks.

        Data sources that do not support date filtering should validate ``since``
        via :meth:`parse_since` and return ``self.empty_stream()`` when a
        non-``None`` date is supplied.
        """
        return iter(())

    @staticmethod
    def validate_limit(limit: int | None) -> None:
        """Validate that an optional ``limit`` argument is non-negative."""
        if limit is not None and limit < 0:
            raise ValueError(f"limit must be non-negative, got {limit}.")

    @staticmethod
    def parse_since(since: str | dt.date | None) -> dt.date | None:
        """Validate and parse an optional ``since`` ISO date (``YYYY-MM-DD``)."""
        if since is None:
            return None
        if isinstance(since, dt.datetime):
            return since.date()
        if isinstance(since, dt.date):
            return since
        if not isinstance(since, str):
            raise TypeError(
                f"since must be a YYYY-MM-DD string, datetime.date, or None, "
                f"got {type(since).__name__!r}."
            )
        cleaned = since.strip()
        if not cleaned:
            raise ValueError("since must not be blank when provided.")
        if not _ISO_DATE_RE.fullmatch(cleaned):
            raise ValueError(f"since must be an ISO date in YYYY-MM-DD format, got {since!r}.")
        try:
            return dt.date.fromisoformat(cleaned)
        except ValueError as exc:
            raise ValueError(f"Invalid since date {since!r}: {exc}") from exc

    @staticmethod
    def normalize_language(language: str | None) -> str | None:
        """Validate and normalize an optional language code."""
        if language is None:
            return None
        if not isinstance(language, str):
            raise TypeError(f"language must be a str or None, got {type(language).__name__!r}.")
        cleaned = language.strip()
        if not cleaned:
            raise ValueError("language must not be blank when provided.")
        return cleaned.lower()


__all__ = ["DataSource"]
