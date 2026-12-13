"""Wikimedia / Wikipedia MediaWiki Action API data source connector."""

from __future__ import annotations

import datetime as dt
import json
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Any, ClassVar, Literal, Self
from urllib.parse import quote

import httpx

from korpus.base import DataSource
from korpus.exceptions import SourceFetchError
from korpus.http import HttpClient, RateLimiter
from korpus.models import WikipediaDocument
from korpus.pagination import paginate_cursor
from korpus.registry import register_source
from korpus.text import filter_documents_by_search, format_text

ContentType = Literal["wikipedia"]

WIKIMEDIA_API_URL_TEMPLATE = "https://{language}.wikipedia.org/w/api.php"
DEFAULT_LANGUAGE = "en"
DEFAULT_CONTENT_TYPE: ContentType = "wikipedia"
DEFAULT_MIN_REQUEST_INTERVAL = 0.5
DEFAULT_PAGE_SIZE = 20
MAX_PAGE_SIZE = 500
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_FACTOR = 0.5
DEFAULT_MAX_BACKOFF = 60.0
DEFAULT_JITTER = 0.0

_PROP_CONTINUE_KEYS = frozenset({"excontinue", "rvcontinue", "incontinue"})


@dataclass(frozen=True)
class _ParsedWikiPage:
    """Intermediate parsed representation of a MediaWiki Action API page object."""

    source_id: str
    doc_id: str
    title: str
    language: str
    page_id: int | None
    revision_id: int | None
    date: dt.date | dt.datetime | None
    url: str | None
    extract: str | None
    authors: tuple[str, ...]
    extra: dict[str, Any]


def _default_user_agent() -> str:
    try:
        pkg_version = version("korpus")
    except PackageNotFoundError:  # pragma: no cover - fallback when not installed
        pkg_version = "0.1.0"
    return f"korpus/{pkg_version} (https://github.com/kunlubrain/korpus)"


def _normalize_whitespace(text: str | None) -> str:
    if not text:
        return ""
    return " ".join(text.split())


def _clean_optional_str(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _parse_optional_int(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            return int(stripped)
    return None


def _clean_text_param(value: object, *, name: str) -> str | None:
    """Validate an optional non-blank string query parameter."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str or None, got {type(value).__name__!r}.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{name} must not be blank when provided.")
    return cleaned


def _validate_content_type(content_type: object) -> ContentType:
    if not isinstance(content_type, str):
        raise ValueError(
            f"Unsupported content_type {content_type!r}; expected 'wikipedia'."
        )
    cleaned = content_type.strip().lower()
    if cleaned != "wikipedia":
        raise ValueError(
            f"Unsupported content_type {content_type!r}; expected 'wikipedia'."
        )
    return "wikipedia"


def _parse_mediawiki_timestamp(raw: object) -> dt.date | dt.datetime | None:
    cleaned = _clean_optional_str(raw)
    if cleaned is None:
        return None
    normalized = f"{cleaned[:-1]}+00:00" if cleaned.endswith("Z") else cleaned
    try:
        if "T" in normalized or " " in normalized:
            return dt.datetime.fromisoformat(normalized)
        return dt.date.fromisoformat(normalized)
    except ValueError:
        return None


def _resolve_api_url(base_url: str, language: str) -> str:
    if "{language}" in base_url or "{lang}" in base_url:
        return base_url.format(language=language, lang=language)
    return base_url


def _fallback_article_url(language: str, title: str) -> str:
    slug = quote(title.replace(" ", "_"), safe="/:()'")
    return f"https://{language}.wikipedia.org/wiki/{slug}"


def _encode_continue_cursor(cont: Mapping[str, Any] | str | None) -> str | None:
    if cont is None:
        return None
    if isinstance(cont, str):
        cleaned = cont.strip()
        return cleaned or None
    if not cont:
        return None
    return json.dumps(dict(cont), sort_keys=True)


def _apply_cursor_params(
    params: dict[str, Any],
    cursor: str,
    *,
    is_search: bool,
) -> None:
    stripped = cursor.strip()
    if not stripped:
        raise ValueError("cursor must not be blank when provided.")
    if stripped.startswith("{"):
        try:
            decoded = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid cursor JSON {cursor!r}: {exc}") from exc
        if not isinstance(decoded, Mapping):
            raise ValueError("JSON cursor must decode to a mapping of query parameters.")
        for key, value in decoded.items():
            params[str(key)] = value
        return

    if is_search:
        params["gsroffset"] = stripped
    else:
        params["gapcontinue"] = stripped


def _is_missing_or_invalid_page(page: Mapping[str, Any]) -> bool:
    return any(flag in page and page[flag] is not False for flag in ("missing", "invalid"))


def _extract_raw_pages(payload: Any, *, url: str | None = None) -> list[dict[str, Any]]:
    if not isinstance(payload, Mapping):
        raise SourceFetchError(
            "Unexpected Wikimedia API response: expected a JSON object.",
            url=url,
        )

    error_obj = payload.get("error")
    if error_obj:
        if isinstance(error_obj, Mapping):
            detail = (
                _clean_optional_str(error_obj.get("info"))
                or _clean_optional_str(error_obj.get("code"))
                or str(error_obj)
            )
        else:
            detail = str(error_obj)
        raise SourceFetchError(f"Wikimedia API returned an error: {detail}", url=url)

    query_obj = payload.get("query")
    if query_obj is None:
        return []
    if not isinstance(query_obj, Mapping):
        raise SourceFetchError(
            "Unexpected Wikimedia API response: 'query' must be a JSON object.",
            url=url,
        )

    pages_obj = query_obj.get("pages")
    if pages_obj is None:
        return []

    raw_pages: list[dict[str, Any]] = []
    if isinstance(pages_obj, list):
        for item in pages_obj:
            if not isinstance(item, Mapping):
                raise SourceFetchError(
                    "Unexpected Wikimedia API response: page item is not a JSON object.",
                    url=url,
                )
            raw_pages.append(dict(item))
        return raw_pages

    if isinstance(pages_obj, Mapping):
        indexed_items: list[tuple[int, int, dict[str, Any]]] = []
        for pos, item in enumerate(pages_obj.values()):
            if not isinstance(item, Mapping):
                raise SourceFetchError(
                    "Unexpected Wikimedia API response: page item is not a JSON object.",
                    url=url,
                )
            sort_index = _parse_optional_int(item.get("index"))
            indexed_items.append(
                (sort_index if sort_index is not None else pos, pos, dict(item))
            )
        indexed_items.sort(key=lambda entry: (entry[0], entry[1]))
        return [entry[2] for entry in indexed_items]

    raise SourceFetchError(
        "Unexpected Wikimedia API response: 'query.pages' must be a list or object.",
        url=url,
    )


def _extract_continue_mapping(
    payload: Mapping[str, Any],
    *,
    url: str | None = None,
) -> dict[str, Any] | str | None:
    cont = payload.get("continue")
    if cont is None:
        return None
    if isinstance(cont, Mapping):
        return dict(cont) if cont else None
    if isinstance(cont, str):
        cleaned = cont.strip()
        return cleaned or None
    raise SourceFetchError(
        "Unexpected Wikimedia API response: 'continue' must be an object or string.",
        url=url,
    )


def _needs_prop_continuation(
    payload: Mapping[str, Any],
    cont: Mapping[str, Any] | str | None,
) -> bool:
    if not isinstance(cont, Mapping):
        return False
    if "batchcomplete" in payload:
        return False
    return any(key in cont for key in _PROP_CONTINUE_KEYS)


def _merge_page_records(
    merged_by_key: dict[str, dict[str, Any]],
    new_pages: Sequence[dict[str, Any]],
) -> None:
    for page in new_pages:
        page_id = _parse_optional_int(page.get("pageid"))
        title = _clean_optional_str(page.get("title"))
        key = f"id:{page_id}" if page_id is not None else f"title:{title or id(page)}"
        existing = merged_by_key.get(key)
        if existing is None:
            merged_by_key[key] = dict(page)
            continue

        for field, value in page.items():
            if field not in existing or existing[field] in (None, "", []):
                existing[field] = value


def _extract_authors(page: Mapping[str, Any]) -> tuple[str, ...]:
    authors: list[str] = []
    seen: set[str] = set()

    def _add_author(raw_name: object) -> None:
        cleaned = _normalize_whitespace(_clean_optional_str(raw_name))
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            authors.append(cleaned)

    contributors = page.get("contributors")
    if isinstance(contributors, Sequence) and not isinstance(contributors, str | bytes):
        for contributor in contributors:
            if isinstance(contributor, Mapping):
                _add_author(contributor.get("name") or contributor.get("user"))
            elif isinstance(contributor, str):
                _add_author(contributor)

    revisions = page.get("revisions")
    if isinstance(revisions, Sequence) and not isinstance(revisions, str | bytes):
        for rev in revisions:
            if isinstance(rev, Mapping):
                _add_author(rev.get("user"))

    return tuple(authors)


def _parse_page(
    page: Mapping[str, Any],
    *,
    language: str,
    request_url: str | None = None,
) -> _ParsedWikiPage:
    page_id = _parse_optional_int(page.get("pageid"))
    raw_title = _clean_optional_str(page.get("title"))
    if raw_title is None and page_id is None:
        raise SourceFetchError(
            "Wikimedia page object is missing required 'pageid' and 'title' fields.",
            url=request_url,
        )

    title = _normalize_whitespace(raw_title) if raw_title is not None else f"Page {page_id}"
    source_id = str(page_id) if page_id is not None else title
    doc_id = f"wikimedia:{language}:{source_id}"

    revisions = page.get("revisions")
    rev0: Mapping[str, Any] = {}
    if (
        isinstance(revisions, Sequence)
        and not isinstance(revisions, str | bytes)
        and revisions
        and isinstance(revisions[0], Mapping)
    ):
        rev0 = revisions[0]

    revision_id = _parse_optional_int(rev0.get("revid"))
    if revision_id is None:
        revision_id = _parse_optional_int(page.get("lastrevid"))

    date = _parse_mediawiki_timestamp(rev0.get("timestamp"))
    if date is None:
        date = _parse_mediawiki_timestamp(page.get("timestamp"))

    url = _clean_optional_str(page.get("fullurl")) or _clean_optional_str(
        page.get("canonicalurl")
    )
    if url is None and raw_title is not None:
        url = _fallback_article_url(language, raw_title)

    raw_extract = page.get("extract")
    extract = raw_extract if isinstance(raw_extract, str) else None

    authors = _extract_authors(page)

    extra: dict[str, Any] = {}
    namespace = _parse_optional_int(page.get("ns"))
    if namespace is not None:
        extra["namespace"] = namespace

    length = _parse_optional_int(page.get("length"))
    if length is not None:
        extra["length"] = length

    touched = _clean_optional_str(page.get("touched"))
    if touched is not None:
        extra["touched"] = touched

    canonicalurl = _clean_optional_str(page.get("canonicalurl"))
    if canonicalurl is not None:
        extra["canonicalurl"] = canonicalurl

    parent_id = _parse_optional_int(rev0.get("parentid"))
    if parent_id is not None:
        extra["parentid"] = parent_id

    return _ParsedWikiPage(
        source_id=source_id,
        doc_id=doc_id,
        title=title,
        language=language,
        page_id=page_id,
        revision_id=revision_id,
        date=date,
        url=url,
        extract=extract,
        authors=authors,
        extra=extra,
    )


@register_source("wikimedia")
class WikimediaSource(DataSource):
    """Zero-storage data source connector for the MediaWiki Action API.

    Queries ``https://{lang}.wikipedia.org/w/api.php`` lazily using MediaWiki
    ``continue`` cursor pagination without storing dumps or files on disk,
    enforces polite rate limiting and exponential backoff on HTTP 429/5xx, and
    yields :class:`~korpus.models.WikipediaDocument` instances.
    """

    name: ClassVar[str] = "wikimedia"

    def __init__(
        self,
        *,
        base_url: str = WIKIMEDIA_API_URL_TEMPLATE,
        content_type: str = DEFAULT_CONTENT_TYPE,
        language: str = DEFAULT_LANGUAGE,
        client: HttpClient | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout: float | httpx.Timeout = 30.0,
        user_agent: str | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
        max_backoff: float = DEFAULT_MAX_BACKOFF,
        jitter: float = DEFAULT_JITTER,
        requests_per_second: float | None = None,
        min_request_interval: float | None = None,
        rate_limiter: RateLimiter | None = None,
        page_size: int = DEFAULT_PAGE_SIZE,
        include_revisions: bool = True,
        text_page_size: int | None = None,
        page_separator: str | None = "\f",
        join_separator: str = "\n\n",
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty string.")
        validated_content_type = _validate_content_type(content_type)
        normalized_language = self.normalize_language(language)
        assert normalized_language is not None

        if page_size <= 0 or page_size > MAX_PAGE_SIZE:
            raise ValueError(
                f"page_size must be between 1 and {MAX_PAGE_SIZE}, got {page_size}."
            )
        if text_page_size is not None and text_page_size <= 0:
            raise ValueError(f"text_page_size must be positive, got {text_page_size}.")

        resolved_user_agent: str
        if user_agent is not None:
            if not isinstance(user_agent, str):
                raise TypeError(
                    f"user_agent must be a str or None, got {type(user_agent).__name__!r}."
                )
            stripped_ua = user_agent.strip()
            if not stripped_ua:
                raise ValueError("user_agent must not be blank when provided.")
            resolved_user_agent = stripped_ua
        else:
            resolved_user_agent = _default_user_agent()

        if client is not None and (
            transport is not None
            or rate_limiter is not None
            or requests_per_second is not None
            or min_request_interval is not None
        ):
            raise ValueError(
                "Provide either 'client' or ('transport' / rate parameters), not both."
            )

        provided_rate_controls = sum(
            opt is not None
            for opt in (rate_limiter, requests_per_second, min_request_interval)
        )
        if provided_rate_controls > 1:
            raise ValueError(
                "Provide at most one of 'rate_limiter', 'requests_per_second', "
                "or 'min_request_interval'."
            )

        self.base_url = base_url.strip()
        self.content_type: ContentType = validated_content_type
        self.language = normalized_language
        self.user_agent = resolved_user_agent
        self.page_size = page_size
        self.include_revisions = include_revisions
        self.text_page_size = text_page_size
        self.page_separator = page_separator
        self.join_separator = join_separator

        if client is not None:
            self._client = client
            self._owns_client = False
        else:
            limiter_kwargs: dict[str, Any]
            if rate_limiter is not None:
                limiter_kwargs = {"rate_limiter": rate_limiter}
            elif requests_per_second is not None:
                limiter_kwargs = {"requests_per_second": requests_per_second}
            elif min_request_interval is not None:
                limiter_kwargs = {"min_request_interval": min_request_interval}
            else:
                limiter_kwargs = {"min_request_interval": DEFAULT_MIN_REQUEST_INTERVAL}

            self._client = HttpClient(
                timeout=timeout,
                user_agent=resolved_user_agent,
                max_retries=max_retries,
                backoff_factor=backoff_factor,
                max_backoff=max_backoff,
                jitter=jitter,
                transport=transport,
                sleep=sleep,
                **limiter_kwargs,
            )
            self._owns_client = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the owned :class:`~korpus.http.HttpClient`, if any."""
        if self._owns_client:
            self._client.close()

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
    ) -> Iterator[WikipediaDocument]:
        """Stream Wikipedia articles from the MediaWiki Action API lazily.

        Args:
            query: Optional search/topic query. Uses ``generator=search`` when
                provided and ``generator=allpages`` when ``None``.
            paged: When ``False`` (default), populate ``body`` and leave
                ``pages=None``. When ``True``, populate ``pages`` as
                ``list[str]`` and leave ``body=None``.
            since: Optional inclusive lower-bound revision date in
                ``YYYY-MM-DD`` ISO format (or :class:`datetime.date`). Filters
                articles by revision timestamp (``date >= since_date``), or
                returns an empty stream when ``include_revisions=False``.
            language: Optional ISO language code (default ``"en"``) normalized
                via :meth:`normalize_language` to target
                ``https://{language}.wikipedia.org/w/api.php``.
            limit: Maximum number of articles to yield after any client-side
                filtering, or ``None`` for all available results. ``0`` yields
                nothing without making HTTP requests.
            search: Optional search pattern applied via
                :func:`~korpus.text.filter_documents_by_search` against
                extracted ``body`` or ``pages`` while respecting ``limit``.
            include_authors: When ``True``, populate ``Document.authors`` from
                contributor/revision metadata (or ``[]`` if unavailable); when
                ``False`` (default), leave ``Document.authors`` empty.
            **kwargs: Optional per-call overrides:
                ``content_type`` (``"wikipedia"``), ``cursor`` (``str | None``),
                ``page_size`` (``int``), ``include_revisions`` (``bool``),
                ``text_page_size`` (``int | None``), ``page_separator``
                (``str | None``), ``join_separator`` (``str``).
        """
        self.validate_limit(limit)
        since_date = self.parse_since(since)
        normalized_language = self.normalize_language(language)
        active_language = normalized_language if normalized_language is not None else self.language
        cleaned_query = _clean_text_param(query, name="query")

        _validate_content_type(kwargs.pop("content_type", self.content_type))

        initial_cursor_raw: str | None = kwargs.pop("cursor", None)
        initial_cursor: str | None = None
        if initial_cursor_raw is not None:
            if not isinstance(initial_cursor_raw, str):
                raise TypeError(
                    f"cursor must be a str or None, got {type(initial_cursor_raw).__name__!r}."
                )
            initial_cursor = initial_cursor_raw.strip()
            if not initial_cursor:
                raise ValueError("cursor must not be blank when provided.")
            _apply_cursor_params({}, initial_cursor, is_search=cleaned_query is not None)

        page_size = int(kwargs.pop("page_size", self.page_size))
        if page_size <= 0 or page_size > MAX_PAGE_SIZE:
            raise ValueError(
                f"page_size must be between 1 and {MAX_PAGE_SIZE}, got {page_size}."
            )

        include_revisions = bool(kwargs.pop("include_revisions", self.include_revisions))

        text_page_size: int | None = kwargs.pop("text_page_size", self.text_page_size)
        if text_page_size is not None and text_page_size <= 0:
            raise ValueError(f"text_page_size must be positive, got {text_page_size}.")

        page_separator: str | None = kwargs.pop("page_separator", self.page_separator)
        join_separator: str = kwargs.pop("join_separator", self.join_separator)

        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise TypeError(
                f"Unexpected keyword argument(s) for WikimediaSource.stream(): {unknown}"
            )

        # Validate search pattern eagerly even if limit == 0 or since is unsupported.
        filter_documents_by_search((), search, limit=limit)

        if not include_revisions and since_date is not None:
            return self.empty_stream()

        if limit == 0:
            return self.empty_stream()

        target_url = _resolve_api_url(self.base_url, active_language)
        needs_client_filtering = (since_date is not None) or (search is not None)
        upstream_limit = None if needs_client_filtering else limit

        documents = self._iter_documents(
            target_url=target_url,
            language=active_language,
            query=cleaned_query,
            initial_cursor=initial_cursor,
            page_size=page_size,
            include_revisions=include_revisions,
            include_authors=include_authors,
            since_date=since_date,
            paged=paged,
            upstream_limit=upstream_limit,
            text_page_size=text_page_size,
            page_separator=page_separator,
            join_separator=join_separator,
        )
        return filter_documents_by_search(documents, search, limit=limit)

    def _build_base_params(
        self,
        *,
        query: str | None,
        batch_size: int,
        include_revisions: bool,
        include_authors: bool,
    ) -> dict[str, Any]:
        props = ["extracts", "info"]
        if include_revisions:
            props.append("revisions")

        params: dict[str, Any] = {
            "action": "query",
            "format": "json",
            "formatversion": 2,
            "prop": "|".join(props),
            "explaintext": 1,
            "exlimit": "max",
            "inprop": "url",
            "redirects": 1,
        }
        if include_revisions:
            params["rvprop"] = "ids|timestamp|user" if include_authors else "ids|timestamp"

        if query is not None:
            params["generator"] = "search"
            params["gsrsearch"] = query
            params["gsrnamespace"] = 0
            params["gsrlimit"] = batch_size
        else:
            params["generator"] = "allpages"
            params["gapnamespace"] = 0
            params["gapfilterredir"] = "nonredirects"
            params["gaplimit"] = batch_size

        return params

    def _iter_documents(
        self,
        *,
        target_url: str,
        language: str,
        query: str | None,
        initial_cursor: str | None,
        page_size: int,
        include_revisions: bool,
        include_authors: bool,
        since_date: dt.date | None,
        paged: bool,
        upstream_limit: int | None,
        text_page_size: int | None,
        page_separator: str | None,
        join_separator: str,
    ) -> Iterator[WikipediaDocument]:
        fetched_count = 0

        def fetch_page(cursor: str | None) -> tuple[list[_ParsedWikiPage], str | None]:
            nonlocal fetched_count

            batch_size = page_size
            if upstream_limit is not None:
                remaining = upstream_limit - fetched_count
                if remaining <= 0:
                    return [], None
                batch_size = min(page_size, remaining)

            base_params = self._build_base_params(
                query=query,
                batch_size=batch_size,
                include_revisions=include_revisions,
                include_authors=include_authors,
            )
            request_params = dict(base_params)
            if cursor is not None:
                _apply_cursor_params(request_params, cursor, is_search=query is not None)

            payload = self._client.get_json(target_url, params=request_params)
            raw_pages = _extract_raw_pages(payload, url=target_url)
            cont = _extract_continue_mapping(payload, url=target_url)

            if _needs_prop_continuation(payload, cont):
                merged_by_key: dict[str, dict[str, Any]] = {}
                _merge_page_records(merged_by_key, raw_pages)
                prev_cont: Mapping[str, Any] | str | None = None

                while _needs_prop_continuation(payload, cont) and cont != prev_cont:
                    prev_cont = cont
                    next_params = dict(base_params)
                    if cursor is not None:
                        _apply_cursor_params(next_params, cursor, is_search=query is not None)
                    assert isinstance(cont, Mapping)
                    next_params.update(cont)

                    payload = self._client.get_json(target_url, params=next_params)
                    batch_pages = _extract_raw_pages(payload, url=target_url)
                    _merge_page_records(merged_by_key, batch_pages)
                    cont = _extract_continue_mapping(payload, url=target_url)

                raw_pages = list(merged_by_key.values())

            parsed_pages = [
                _parse_page(raw_page, language=language, request_url=target_url)
                for raw_page in raw_pages
                if not _is_missing_or_invalid_page(raw_page)
            ]
            fetched_count += len(parsed_pages)

            next_cursor = _encode_continue_cursor(cont)
            if next_cursor == cursor:
                next_cursor = None
            return parsed_pages, next_cursor

        for page in paginate_cursor(
            fetch_page,
            initial_cursor=initial_cursor,
            limit=upstream_limit,
        ):
            if since_date is not None:
                if page.date is None:
                    continue
                article_date = (
                    page.date.date() if isinstance(page.date, dt.datetime) else page.date
                )
                if article_date < since_date:
                    continue

            text_content = format_text(
                page.extract,
                paged=paged,
                page_size=text_page_size,
                page_separator=page_separator,
                join_separator=join_separator,
            )

            yield WikipediaDocument(
                id=page.doc_id,
                source_id=page.source_id,
                title=page.title,
                date=page.date,
                url=page.url,
                language=page.language,
                page_id=page.page_id,
                revision_id=page.revision_id,
                authors=list(page.authors) if include_authors else [],
                extra=dict(page.extra),
                **text_content.as_dict(),
            )


__all__ = [
    "DEFAULT_BACKOFF_FACTOR",
    "DEFAULT_CONTENT_TYPE",
    "DEFAULT_JITTER",
    "DEFAULT_LANGUAGE",
    "DEFAULT_MAX_BACKOFF",
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_MIN_REQUEST_INTERVAL",
    "DEFAULT_PAGE_SIZE",
    "MAX_PAGE_SIZE",
    "WIKIMEDIA_API_URL_TEMPLATE",
    "WikimediaSource",
]
