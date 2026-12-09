"""Shared helpers for formatting, splitting, and searching document text."""

import re
from collections.abc import Iterable, Iterator, Sequence
from typing import NamedTuple, TypedDict, TypeVar

from korpus.base import DataSource
from korpus.models import Document

_DocT = TypeVar("_DocT", bound=Document)


class TextFields(TypedDict):
    """Typed keyword-argument mapping for unpacking into :class:`~korpus.models.Document`."""

    body: str | None
    pages: list[str] | None


class TextContent(NamedTuple):
    """Mutually exclusive text representation matching :class:`~korpus.models.Document`.

    At most one of ``body`` or ``pages`` is non-``None``.
    """

    body: str | None = None
    pages: list[str] | None = None

    def as_dict(self) -> TextFields:
        """Return ``{"body": self.body, "pages": self.pages}`` for model unpacking."""
        return {"body": self.body, "pages": self.pages}


def _chunk_text(text: str, max_chars: int, *, strip_pages: bool) -> list[str]:
    chunks: list[str] = []
    remaining = text.strip() if strip_pages else text

    while remaining:
        if len(remaining) <= max_chars:
            chunks.append(remaining)
            break

        window = remaining[: max_chars + 1]
        split_at = -1
        for delimiter in ("\n\n", "\n", " "):
            idx = window.rfind(delimiter)
            if idx > 0:
                split_at = idx
                break
        if split_at <= 0:
            split_at = max_chars

        chunk = remaining[:split_at]
        if strip_pages:
            chunk = chunk.strip()
            remaining = remaining[split_at:].strip()
        else:
            remaining = remaining[split_at:]

        if chunk:
            chunks.append(chunk)

    return chunks


def split_pages(
    text: str,
    *,
    max_chars: int | None = None,
    separator: str | None = "\f",
    strip_pages: bool = True,
) -> list[str]:
    """Split a text string into a list of non-empty page strings.

    If ``separator`` is non-empty and appears in ``text``, the text is first split
    on ``separator``. When ``max_chars`` is provided, any section exceeding
    ``max_chars`` is further split cleanly along paragraph, line, or word
    boundaries where possible.
    """
    if max_chars is not None and max_chars <= 0:
        raise ValueError(f"max_chars must be positive, got {max_chars}.")

    if not text:
        return []

    sections = text.split(separator) if separator else [text]

    pages: list[str] = []
    for section in sections:
        cleaned = section.strip() if strip_pages else section
        if not cleaned:
            continue
        if max_chars is not None and len(cleaned) > max_chars:
            pages.extend(_chunk_text(cleaned, max_chars, strip_pages=strip_pages))
        else:
            pages.append(cleaned)

    return pages


def join_pages(
    pages: Sequence[str],
    *,
    separator: str = "\n\n",
    strip_pages: bool = True,
) -> str | None:
    """Join a sequence of page strings into a single body string, or ``None`` if empty."""
    cleaned = [page.strip() if strip_pages else page for page in pages]
    non_empty = [page for page in cleaned if page]
    if not non_empty:
        return None
    return separator.join(non_empty)


def format_text(
    text: str | None = None,
    *,
    pages: Sequence[str] | None = None,
    paged: bool = False,
    page_size: int | None = None,
    page_separator: str | None = "\f",
    join_separator: str = "\n\n",
    strip: bool = True,
) -> TextContent:
    """Convert plain text or raw pages into mutually exclusive ``(body, pages)`` fields.

    Args:
        text: Plain text string produced by a source, mutually exclusive with ``pages``.
        pages: Sequence of page strings produced by a source, mutually exclusive with ``text``.
        paged: When ``False`` (default), returns ``TextContent(body=..., pages=None)``.
            When ``True``, returns ``TextContent(body=None, pages=[...])``.
        page_size: Optional maximum character length per page when ``paged=True``.
        page_separator: Separator used to split plain text into pages (default ``"\\f"``).
        join_separator: Separator used to join ``pages`` into a single ``body``
            when ``paged=False`` (default ``"\\n\\n"``).
        strip: Whether to strip surrounding whitespace and drop blank segments.

    Returns:
        A :class:`TextContent` named tuple guaranteeing ``body`` and ``pages`` are
        never both populated (and returning ``(None, None)`` when no non-empty
        text is available).
    """
    if text is not None and pages is not None:
        raise ValueError("Provide at most one of 'text' or 'pages', not both.")
    if page_size is not None and page_size <= 0:
        raise ValueError(f"page_size must be positive, got {page_size}.")

    if text is not None:
        cleaned_text = text.strip() if strip else text
        if not cleaned_text:
            return TextContent(body=None, pages=None)
        if not paged:
            return TextContent(body=cleaned_text, pages=None)
        split = split_pages(
            cleaned_text,
            max_chars=page_size,
            separator=page_separator,
            strip_pages=strip,
        )
        if not split:
            return TextContent(body=None, pages=None)
        return TextContent(body=None, pages=split)

    if pages is not None:
        if not paged:
            joined = join_pages(pages, separator=join_separator, strip_pages=strip)
            return TextContent(body=joined, pages=None)

        normalized_pages: list[str] = []
        for page in pages:
            cleaned_page = page.strip() if strip else page
            if not cleaned_page:
                continue
            if page_size is not None and len(cleaned_page) > page_size:
                normalized_pages.extend(
                    split_pages(
                        cleaned_page,
                        max_chars=page_size,
                        separator=page_separator,
                        strip_pages=strip,
                    )
                )
            else:
                normalized_pages.append(cleaned_page)

        if not normalized_pages:
            return TextContent(body=None, pages=None)
        return TextContent(body=None, pages=normalized_pages)

    return TextContent(body=None, pages=None)


def _compile_search_pattern(pattern: str | re.Pattern[str]) -> re.Pattern[str]:
    """Validate and compile a client-side search pattern with ``re.IGNORECASE``."""
    if isinstance(pattern, re.Pattern):
        if not isinstance(pattern.pattern, str):
            raise TypeError("search pattern must be a str regex pattern, not bytes.")
        return pattern
    if not isinstance(pattern, str):
        raise TypeError(
            f"search pattern must be a str or re.Pattern, got {type(pattern).__name__!r}."
        )
    if not pattern.strip():
        raise ValueError("search pattern must not be blank when provided.")
    try:
        return re.compile(pattern, re.IGNORECASE)
    except re.error as exc:
        raise ValueError(f"Invalid search regex pattern {pattern!r}: {exc}") from exc


def matches_search(doc: Document, pattern: str | re.Pattern[str]) -> bool:
    """Return ``True`` if ``pattern`` matches ``doc.body`` or any item in ``doc.pages``.

    String patterns are compiled and matched with ``re.IGNORECASE``. Pre-compiled
    :class:`re.Pattern` instances are matched using their existing flags.
    Metadata-only documents (``body=None`` and ``pages=None``) and documents
    with empty text return ``False``.

    Raises:
        TypeError: If ``pattern`` is neither a ``str`` nor a string
            :class:`re.Pattern`.
        ValueError: If ``pattern`` is blank or an invalid regular expression.
    """
    compiled = _compile_search_pattern(pattern)
    if doc.body is not None:
        return compiled.search(doc.body) is not None
    if doc.pages is not None:
        return any(compiled.search(page) is not None for page in doc.pages)
    return False


def filter_documents_by_search(
    docs: Iterable[_DocT],
    search: str | re.Pattern[str] | None,
    *,
    limit: int | None = None,
) -> Iterator[_DocT]:
    """Lazily filter ``docs`` by case-insensitive regex ``search`` and cap at ``limit``.

    Args:
        docs: Upstream iterable of :class:`~korpus.models.Document` instances.
        search: Optional regex pattern string (compiled with ``re.IGNORECASE``)
            or pre-compiled :class:`re.Pattern`. When ``None``, yields upstream
            documents without text filtering.
        limit: Maximum number of matching documents to yield, or ``None`` for
            no limit. When ``0``, yields nothing without consuming ``docs``.

    Returns:
        A lazy iterator yielding matching documents up to ``limit``.

    Raises:
        TypeError: If ``search`` is not ``None``, ``str``, or a string
            :class:`re.Pattern`.
        ValueError: If ``limit`` is negative, or if ``search`` is blank or an
            invalid regular expression.
    """
    DataSource.validate_limit(limit)
    compiled = _compile_search_pattern(search) if search is not None else None

    def _iterate() -> Iterator[_DocT]:
        if limit == 0:
            return
        yielded = 0
        for doc in docs:
            if compiled is None or matches_search(doc, compiled):
                yield doc
                yielded += 1
                if limit is not None and yielded >= limit:
                    return

    return _iterate()


__all__ = [
    "TextContent",
    "TextFields",
    "filter_documents_by_search",
    "format_text",
    "join_pages",
    "matches_search",
    "split_pages",
]
