"""Shared pagination helpers for streaming korpus data sources."""

from collections.abc import Callable, Iterator, Sequence
from typing import TypeVar

from korpus.base import DataSource

_ItemT = TypeVar("_ItemT")


def paginate_offset(
    fetch_page: Callable[[int, int], Sequence[_ItemT]],
    *,
    page_size: int = 100,
    start_offset: int = 0,
    limit: int | None = None,
) -> Iterator[_ItemT]:
    """Iterate items from an offset/limit-paginated endpoint.

    Args:
        fetch_page: Callable accepting ``(offset, batch_limit)`` and returning a
            sequence of items for that page.
        page_size: Maximum number of items requested per page. Must be positive.
        start_offset: Initial zero-based item offset. Must be non-negative.
        limit: Optional maximum total number of items to yield.

    Yields:
        Individual items returned by ``fetch_page`` up to ``limit``.
    """
    if page_size <= 0:
        raise ValueError(f"page_size must be positive, got {page_size}.")
    if start_offset < 0:
        raise ValueError(f"start_offset must be non-negative, got {start_offset}.")
    DataSource.validate_limit(limit)

    if limit == 0:
        return

    offset = start_offset
    yielded = 0

    while True:
        batch_limit = min(page_size, limit - yielded) if limit is not None else page_size
        items = fetch_page(offset, batch_limit)
        if not items:
            return

        for item in items:
            yield item
            yielded += 1
            if limit is not None and yielded >= limit:
                return

        if len(items) < batch_limit:
            return
        offset += len(items)


def paginate_cursor(
    fetch_page: Callable[[str | None], tuple[Sequence[_ItemT], str | None]],
    *,
    initial_cursor: str | None = None,
    limit: int | None = None,
) -> Iterator[_ItemT]:
    """Iterate items from a cursor-paginated endpoint.

    Args:
        fetch_page: Callable accepting the current ``cursor`` (``None`` or an
            initial cursor string on the first request) and returning a tuple
            ``(items, next_cursor)``.
        initial_cursor: Optional starting cursor passed to the first call.
        limit: Optional maximum total number of items to yield.

    Yields:
        Individual items returned across pages up to ``limit``.
    """
    DataSource.validate_limit(limit)

    if limit == 0:
        return

    cursor = initial_cursor
    yielded = 0

    while True:
        items, next_cursor = fetch_page(cursor)
        if not items:
            return

        for item in items:
            yield item
            yielded += 1
            if limit is not None and yielded >= limit:
                return

        if not next_cursor:
            return
        cursor = next_cursor


__all__ = [
    "paginate_cursor",
    "paginate_offset",
]
