"""Abstract base classes for korpus data sources."""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any, ClassVar

from korpus.models import Document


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
        limit: int | None = None,
        **kwargs: Any,
    ) -> Iterator[Document]:
        """Stream documents matching ``query`` from the data source.

        Args:
            query: Optional search or filter query supported by the source.
            paged: Controls text representation on yielded documents. When
                ``False`` (default), populate ``body`` (when text is available)
                and leave ``pages=None``. When ``True``, populate ``pages``
                (when text is available) and leave ``body=None``.
            limit: Maximum number of documents to yield, or ``None`` for no
                explicit limit.
            **kwargs: Additional source-specific streaming options.

        Yields:
            :class:`~korpus.models.Document` instances (or subclasses).
        """

    @staticmethod
    def validate_limit(limit: int | None) -> None:
        """Validate that an optional ``limit`` argument is non-negative."""
        if limit is not None and limit < 0:
            raise ValueError(f"limit must be non-negative, got {limit}.")


__all__ = ["DataSource"]
