"""OpenAlex Works API data source connector."""

from __future__ import annotations

import datetime as dt
import importlib
import io
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Self
from urllib.parse import urlparse

import httpx

from korpus.base import DataSource
from korpus.exceptions import KorpusError, SourceFetchError
from korpus.http import HttpClient, RateLimiter
from korpus.models import ScientificPaperDocument
from korpus.pagination import paginate_cursor
from korpus.registry import register_source
from korpus.text import TextContent, format_text

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
DEFAULT_MIN_REQUEST_INTERVAL = 0.1
DEFAULT_INITIAL_CURSOR = "*"
MAX_PAGE_SIZE = 200

TextMode = Literal["abstract", "fulltext", "pdf"]
PdfExtractor = Callable[[bytes], str | Sequence[str]]


@dataclass(frozen=True)
class _ParsedWork:
    """Intermediate parsed representation of an OpenAlex work JSON object."""

    source_id: str
    doc_id: str
    title: str
    date: dt.date | dt.datetime | None
    url: str | None
    pdf_url: str | None
    doi: str | None
    authors: tuple[str, ...]
    abstract: str | None
    fulltext: str | list[str] | None
    extra: dict[str, Any]


def _normalize_whitespace(text: str | None) -> str:
    if not text:
        return ""
    return " ".join(text.split())


def _clean_optional_str(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _extract_openalex_id(raw_id: str) -> str:
    cleaned = raw_id.strip()
    if not cleaned:
        return ""
    if cleaned.lower().startswith("openalex:"):
        return cleaned.split(":", 1)[1].strip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme in ("http", "https") and parsed.netloc:
        path = parsed.path.strip("/")
        if "/" in path:
            return path.rsplit("/", 1)[-1]
        return path
    return cleaned.strip("/")


def _normalize_doi(raw_doi: object) -> str | None:
    cleaned = _clean_optional_str(raw_doi)
    if cleaned is None:
        return None
    lower = cleaned.lower()
    if lower.startswith("doi:"):
        cleaned = cleaned[4:].strip()
    else:
        parsed = urlparse(cleaned)
        if parsed.scheme in ("http", "https") and "doi.org" in parsed.netloc.lower():
            cleaned = parsed.path.strip("/")
    return cleaned or None


def _parse_openalex_date(raw: object) -> dt.date | dt.datetime | None:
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


def reconstruct_abstract(
    inverted_index: Mapping[str, Sequence[int]] | None,
) -> str | None:
    """Reconstruct ordered abstract text from an OpenAlex ``abstract_inverted_index``."""
    if not inverted_index or not isinstance(inverted_index, Mapping):
        return None

    positioned_tokens: list[tuple[int, str]] = []
    for raw_token, positions in inverted_index.items():
        if not isinstance(raw_token, str) or not isinstance(positions, Sequence) or isinstance(
            positions, str | bytes
        ):
            continue
        token = _normalize_whitespace(raw_token)
        if not token:
            continue
        for pos in positions:
            if isinstance(pos, int) and not isinstance(pos, bool) and pos >= 0:
                positioned_tokens.append((pos, token))

    if not positioned_tokens:
        return None

    positioned_tokens.sort(key=lambda item: item[0])
    return " ".join(token for _, token in positioned_tokens)


def _format_select(select: str | Sequence[str]) -> str:
    if isinstance(select, str):
        items = [part.strip() for part in select.split(",") if part.strip()]
    else:
        items = [part.strip() for part in select if isinstance(part, str) and part.strip()]
    if not items:
        raise ValueError("select must contain at least one non-empty field name.")
    return ",".join(items)


def _validate_text_mode(text_mode: str) -> TextMode:
    if text_mode not in ("abstract", "fulltext", "pdf"):
        raise ValueError(f"text_mode must be 'abstract', 'fulltext', or 'pdf', got {text_mode!r}.")
    return text_mode  # type: ignore[return-value]


def _clean_search_param(value: object, *, name: str) -> str | None:
    """Validate an optional non-blank string search parameter."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str or None, got {type(value).__name__!r}.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{name} must not be blank when provided.")
    return cleaned


def _build_filter_expr(
    base_filter: str | None,
    *,
    since_date: dt.date | None,
    language: str | None,
) -> str | None:
    """Merge caller-supplied OpenAlex filter clauses with ``since`` and ``language``."""
    clauses: list[str] = []
    if base_filter is not None:
        clauses.append(base_filter)
    if since_date is not None:
        clauses.append(f"from_publication_date:{since_date.isoformat()}")
    if language is not None:
        clauses.append(f"language:{language}")
    return ",".join(clauses) if clauses else None


def _resolve_pdf_extractor(pdf_extractor: PdfExtractor | None) -> PdfExtractor:
    if pdf_extractor is not None:
        return pdf_extractor
    try:
        pypdf = importlib.import_module("pypdf")
    except ImportError as exc:
        raise KorpusError(
            "PDF text extraction requires a 'pdf_extractor' callable or the 'pypdf' package."
        ) from exc

    def _extract_with_pypdf(data: bytes) -> list[str]:
        try:
            reader = pypdf.PdfReader(io.BytesIO(data))
            return [page.extract_text() or "" for page in reader.pages]
        except Exception as exc:  # pragma: no cover - depends on external pypdf
            raise SourceFetchError(f"Failed to extract text from OpenAlex PDF: {exc}") from exc

    return _extract_with_pypdf


def _extract_location_urls(location: object) -> tuple[str | None, str | None, str | None]:
    if not isinstance(location, Mapping):
        return None, None, None
    landing = _clean_optional_str(location.get("landing_page_url"))
    pdf = _clean_optional_str(location.get("pdf_url"))
    source_name: str | None = None
    source_obj = location.get("source")
    if isinstance(source_obj, Mapping):
        source_name = _clean_optional_str(source_obj.get("display_name"))
    return landing, pdf, source_name


def _parse_work(work: Mapping[str, Any], *, request_url: str | None = None) -> _ParsedWork:
    ids_obj = work.get("ids")
    ids_map = ids_obj if isinstance(ids_obj, Mapping) else {}

    raw_id = _clean_optional_str(work.get("id")) or _clean_optional_str(ids_map.get("openalex"))
    if raw_id is None:
        raise SourceFetchError(
            "OpenAlex work object is missing required 'id' field.",
            url=request_url,
        )

    source_id = _extract_openalex_id(raw_id)
    if not source_id:
        raise SourceFetchError(
            f"OpenAlex work object has invalid 'id' value: {raw_id!r}.",
            url=request_url,
        )
    doc_id = f"openalex:{source_id}"

    raw_title = _clean_optional_str(work.get("title")) or _clean_optional_str(
        work.get("display_name")
    )
    title = _normalize_whitespace(raw_title)

    date = _parse_openalex_date(work.get("publication_date"))

    primary_landing, primary_pdf, primary_venue = _extract_location_urls(
        work.get("primary_location")
    )
    oa_landing, oa_pdf, _ = _extract_location_urls(work.get("best_oa_location"))

    open_access = work.get("open_access")
    oa_map = open_access if isinstance(open_access, Mapping) else {}
    oa_url = _clean_optional_str(oa_map.get("oa_url"))

    openalex_url: str | None = None
    if raw_id.startswith(("http://", "https://")):
        openalex_url = raw_id
    else:
        ids_openalex = _clean_optional_str(ids_map.get("openalex"))
        if ids_openalex and ids_openalex.startswith(("http://", "https://")):
            openalex_url = ids_openalex

    pdf_url = oa_pdf or primary_pdf
    url = primary_landing or oa_landing or oa_url or openalex_url or pdf_url

    doi = _normalize_doi(work.get("doi")) or _normalize_doi(ids_map.get("doi"))

    abstract = reconstruct_abstract(work.get("abstract_inverted_index"))

    raw_fulltext = work.get("fulltext")
    fulltext: str | list[str] | None = None
    if isinstance(raw_fulltext, str):
        cleaned_ft = raw_fulltext.strip()
        if cleaned_ft:
            fulltext = cleaned_ft
    elif isinstance(raw_fulltext, Sequence) and not isinstance(raw_fulltext, bytes):
        pages = [item.strip() for item in raw_fulltext if isinstance(item, str) and item.strip()]
        if pages:
            fulltext = pages

    authors: list[str] = []
    extra: dict[str, Any] = {}
    authorships = work.get("authorships")
    if isinstance(authorships, Sequence) and not isinstance(authorships, str | bytes):
        for authorship in authorships:
            if not isinstance(authorship, Mapping):
                continue
            author = authorship.get("author")
            name: str | None = None
            if isinstance(author, Mapping):
                name = _clean_optional_str(author.get("display_name"))
            if name is None:
                name = _clean_optional_str(authorship.get("raw_author_name"))
            if name is not None:
                normalized_name = _normalize_whitespace(name)
                if normalized_name:
                    authors.append(normalized_name)
        if authors:
            extra["authors"] = list(authors)

    pub_year = work.get("publication_year")
    if isinstance(pub_year, int) and not isinstance(pub_year, bool):
        extra["publication_year"] = pub_year

    work_type = _clean_optional_str(work.get("type"))
    if work_type is not None:
        extra["type"] = work_type

    language = _clean_optional_str(work.get("language"))
    if language is not None:
        extra["language"] = language

    cited_by_count = work.get("cited_by_count")
    if isinstance(cited_by_count, int) and not isinstance(cited_by_count, bool):
        extra["cited_by_count"] = cited_by_count

    if isinstance(oa_map.get("is_oa"), bool):
        extra["is_oa"] = oa_map["is_oa"]
    oa_status = _clean_optional_str(oa_map.get("oa_status"))
    if oa_status is not None:
        extra["oa_status"] = oa_status
    if oa_url is not None:
        extra["oa_url"] = oa_url
    if pdf_url is not None:
        extra["pdf_url"] = pdf_url
    if primary_venue is not None:
        extra["venue"] = primary_venue
    if openalex_url is not None:
        extra["openalex_url"] = openalex_url

    primary_topic = work.get("primary_topic")
    if isinstance(primary_topic, Mapping):
        topic_name = _clean_optional_str(primary_topic.get("display_name"))
        if topic_name is not None:
            extra["primary_topic"] = topic_name

    return _ParsedWork(
        source_id=source_id,
        doc_id=doc_id,
        title=title,
        date=date,
        url=url,
        pdf_url=pdf_url,
        doi=doi,
        authors=tuple(authors),
        abstract=abstract,
        fulltext=fulltext,
        extra=extra,
    )


def _parse_works_page(
    payload: Any,
    *,
    url: str | None = None,
) -> tuple[list[_ParsedWork], str | None]:
    if not isinstance(payload, Mapping):
        raise SourceFetchError(
            "Unexpected OpenAlex API response: expected a JSON object.",
            url=url,
        )

    if payload.get("error"):
        detail = payload.get("message") or payload["error"]
        raise SourceFetchError(f"OpenAlex API returned an error: {detail}", url=url)

    raw_results = payload.get("results")
    if not isinstance(raw_results, list):
        raise SourceFetchError(
            "Unexpected OpenAlex API response: missing 'results' list.",
            url=url,
        )

    works: list[_ParsedWork] = []
    for item in raw_results:
        if not isinstance(item, Mapping):
            raise SourceFetchError(
                "Unexpected OpenAlex API response: work item is not a JSON object.",
                url=url,
            )
        works.append(_parse_work(item, request_url=url))

    meta = payload.get("meta")
    next_cursor: str | None = None
    if isinstance(meta, Mapping):
        next_cursor = _clean_optional_str(meta.get("next_cursor"))

    return works, next_cursor


@register_source("openalex")
class OpenAlexSource(DataSource):
    """Data source connector for the OpenAlex Works API.

    Queries ``api.openalex.org/works`` using cursor-based pagination
    (``cursor=*`` / ``meta.next_cursor``), supports optional polite-pool
    ``mailto`` and ``api_key`` configuration, reconstructs abstracts from
    ``abstract_inverted_index``, and yields
    :class:`~korpus.models.ScientificPaperDocument` instances lazily.
    """

    name: ClassVar[str] = "openalex"

    def __init__(
        self,
        *,
        base_url: str = OPENALEX_WORKS_URL,
        mailto: str | None = None,
        api_key: str | None = None,
        client: HttpClient | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout: float | httpx.Timeout = 30.0,
        user_agent: str | None = None,
        max_retries: int = 3,
        backoff_factor: float = 0.5,
        min_request_interval: float = DEFAULT_MIN_REQUEST_INTERVAL,
        rate_limiter: RateLimiter | None = None,
        page_size: int = 100,
        filter: str | None = None,
        sort: str | None = None,
        select: str | Sequence[str] | None = None,
        text_mode: TextMode = "abstract",
        pdf_extractor: PdfExtractor | None = None,
        fallback_to_abstract: bool = True,
        text_page_size: int | None = None,
        page_separator: str | None = "\f",
        join_separator: str = "\n\n",
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if page_size <= 0 or page_size > MAX_PAGE_SIZE:
            raise ValueError(
                f"page_size must be between 1 and {MAX_PAGE_SIZE}, got {page_size}."
            )
        if text_page_size is not None and text_page_size <= 0:
            raise ValueError(f"text_page_size must be positive, got {text_page_size}.")
        if mailto is not None and not mailto.strip():
            raise ValueError("mailto must not be blank when provided.")
        if api_key is not None and not api_key.strip():
            raise ValueError("api_key must not be blank when provided.")
        if filter is not None and not filter.strip():
            raise ValueError("filter must not be blank when provided.")
        if sort is not None and not sort.strip():
            raise ValueError("sort must not be blank when provided.")

        formatted_select = _format_select(select) if select is not None else None
        validated_mode = _validate_text_mode(text_mode)

        if client is not None and (transport is not None or rate_limiter is not None):
            raise ValueError(
                "Provide either 'client' or ('transport' / 'rate_limiter'), not both."
            )

        self.base_url = base_url
        self.mailto = mailto.strip() if mailto is not None else None
        self.api_key = api_key.strip() if api_key is not None else None
        self.page_size = page_size
        self.filter = filter.strip() if filter is not None else None
        self.sort = sort.strip() if sort is not None else None
        self.select = formatted_select
        self.text_mode: TextMode = validated_mode
        self.pdf_extractor = pdf_extractor
        self.fallback_to_abstract = fallback_to_abstract
        self.text_page_size = text_page_size
        self.page_separator = page_separator
        self.join_separator = join_separator

        if client is not None:
            self._client = client
            self._owns_client = False
        else:
            limiter_kwargs: dict[str, Any] = (
                {"rate_limiter": rate_limiter}
                if rate_limiter is not None
                else {"min_request_interval": min_request_interval}
            )
            self._client = HttpClient(
                timeout=timeout,
                user_agent=user_agent,
                max_retries=max_retries,
                backoff_factor=backoff_factor,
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
    ) -> Iterator[ScientificPaperDocument]:
        """Stream OpenAlex works matching ``query`` lazily as an iterator.

        Args:
            query: Optional full-text search query sent via OpenAlex's ``search``
                parameter. Mutually exclusive with ``search``; providing both
                raises :class:`ValueError`. When both ``query`` and ``search``
                are ``None``, all works (or works matching ``filter``) are
                streamed.
            paged: When ``False`` (default), populate ``body`` and leave
                ``pages=None``. When ``True``, populate ``pages`` as
                ``list[str]`` and leave ``body=None``.
            since: Optional inclusive lower-bound publication date in
                ``YYYY-MM-DD`` ISO format (or a :class:`datetime.date`). When
                provided, appends ``from_publication_date:<YYYY-MM-DD>`` to the
                OpenAlex ``filter`` query parameter.
            language: Optional ISO language code (e.g. ``"en"``). Normalized to
                lowercase and appended as ``language:<code>`` to the OpenAlex
                ``filter`` query parameter.
            limit: Maximum number of works to yield, or ``None`` for all pages.
                ``0`` yields no works without making HTTP requests.
            search: Optional full-text search query sent via OpenAlex's native
                ``search`` parameter. Mutually exclusive with ``query``;
                providing both raises :class:`ValueError`.
            include_authors: When ``True``, populate ``Document.authors`` from
                ``authorships`` (or ``[]`` if unavailable); when ``False``
                (default), leave ``Document.authors`` as ``[]``.
            **kwargs: Optional per-call overrides:
                ``cursor`` (``str``), ``page_size`` (``int``), ``filter`` (``str | None``),
                ``sort`` (``str | None``), ``select`` (``str | Sequence[str] | None``),
                ``mailto`` (``str | None``), ``api_key`` (``str | None``),
                ``text_mode`` (``"abstract" | "fulltext" | "pdf"``),
                ``pdf_extractor`` (callable), ``fallback_to_abstract`` (``bool``),
                ``text_page_size`` (``int | None``), ``page_separator`` (``str | None``),
                ``join_separator`` (``str``).
        """
        self.validate_limit(limit)
        since_date = self.parse_since(since)
        normalized_language = self.normalize_language(language)

        cleaned_query = _clean_search_param(query, name="query")
        cleaned_search = _clean_search_param(search, name="search")
        if cleaned_query is not None and cleaned_search is not None:
            raise ValueError("Provide at most one of 'query' or 'search', not both.")
        search_query = cleaned_search if cleaned_search is not None else cleaned_query

        initial_cursor_raw: str | None = kwargs.pop("cursor", DEFAULT_INITIAL_CURSOR)
        initial_cursor = (
            initial_cursor_raw.strip() if initial_cursor_raw is not None else DEFAULT_INITIAL_CURSOR
        )
        if not initial_cursor:
            raise ValueError("cursor must not be blank when provided.")

        page_size = int(kwargs.pop("page_size", self.page_size))
        if page_size <= 0 or page_size > MAX_PAGE_SIZE:
            raise ValueError(
                f"page_size must be between 1 and {MAX_PAGE_SIZE}, got {page_size}."
            )

        filter_raw: str | None = kwargs.pop("filter", self.filter)
        base_filter: str | None = None
        if filter_raw is not None:
            base_filter = filter_raw.strip()
            if not base_filter:
                raise ValueError("filter must not be blank when provided.")
        filter_expr = _build_filter_expr(
            base_filter,
            since_date=since_date,
            language=normalized_language,
        )

        sort_raw: str | None = kwargs.pop("sort", self.sort)
        sort_expr: str | None = None
        if sort_raw is not None:
            sort_expr = sort_raw.strip()
            if not sort_expr:
                raise ValueError("sort must not be blank when provided.")

        select_raw: str | Sequence[str] | None = kwargs.pop("select", self.select)
        select_fields = _format_select(select_raw) if select_raw is not None else None

        mailto_raw: str | None = kwargs.pop("mailto", self.mailto)
        mailto: str | None = None
        if mailto_raw is not None:
            mailto = mailto_raw.strip()
            if not mailto:
                raise ValueError("mailto must not be blank when provided.")

        api_key_raw: str | None = kwargs.pop("api_key", self.api_key)
        api_key: str | None = None
        if api_key_raw is not None:
            api_key = api_key_raw.strip()
            if not api_key:
                raise ValueError("api_key must not be blank when provided.")

        text_mode = _validate_text_mode(kwargs.pop("text_mode", self.text_mode))
        pdf_extractor: PdfExtractor | None = kwargs.pop("pdf_extractor", self.pdf_extractor)
        fallback_to_abstract = bool(
            kwargs.pop("fallback_to_abstract", self.fallback_to_abstract)
        )
        text_page_size: int | None = kwargs.pop("text_page_size", self.text_page_size)
        if text_page_size is not None and text_page_size <= 0:
            raise ValueError(f"text_page_size must be positive, got {text_page_size}.")

        page_separator: str | None = kwargs.pop("page_separator", self.page_separator)
        join_separator: str = kwargs.pop("join_separator", self.join_separator)

        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise TypeError(
                f"Unexpected keyword argument(s) for OpenAlexSource.stream(): {unknown}"
            )

        return self._iter_documents(
            search_query=search_query,
            initial_cursor=initial_cursor,
            page_size=page_size,
            filter_expr=filter_expr,
            sort_expr=sort_expr,
            select_fields=select_fields,
            mailto=mailto,
            api_key=api_key,
            paged=paged,
            limit=limit,
            include_authors=include_authors,
            text_mode=text_mode,
            pdf_extractor=pdf_extractor,
            fallback_to_abstract=fallback_to_abstract,
            text_page_size=text_page_size,
            page_separator=page_separator,
            join_separator=join_separator,
        )

    def _iter_documents(
        self,
        *,
        search_query: str | None,
        initial_cursor: str,
        page_size: int,
        filter_expr: str | None,
        sort_expr: str | None,
        select_fields: str | None,
        mailto: str | None,
        api_key: str | None,
        paged: bool,
        limit: int | None,
        include_authors: bool,
        text_mode: TextMode,
        pdf_extractor: PdfExtractor | None,
        fallback_to_abstract: bool,
        text_page_size: int | None,
        page_separator: str | None,
        join_separator: str,
    ) -> Iterator[ScientificPaperDocument]:
        fetched_count = 0

        def fetch_page(cursor: str | None) -> tuple[list[_ParsedWork], str | None]:
            nonlocal fetched_count

            batch_size = page_size
            if limit is not None:
                remaining = limit - fetched_count
                if remaining <= 0:
                    return [], None
                batch_size = min(page_size, remaining)

            active_cursor = cursor if cursor is not None else initial_cursor
            params: dict[str, Any] = {
                "per-page": batch_size,
                "cursor": active_cursor,
            }
            if search_query is not None:
                params["search"] = search_query
            if filter_expr is not None:
                params["filter"] = filter_expr
            if sort_expr is not None:
                params["sort"] = sort_expr
            if select_fields is not None:
                params["select"] = select_fields
            if mailto is not None:
                params["mailto"] = mailto
            if api_key is not None:
                params["api_key"] = api_key

            payload = self._client.get_json(self.base_url, params=params)
            works, next_cursor = _parse_works_page(payload, url=self.base_url)
            fetched_count += len(works)
            if next_cursor == active_cursor:
                next_cursor = None
            return works, next_cursor

        for work in paginate_cursor(
            fetch_page,
            initial_cursor=initial_cursor,
            limit=limit,
        ):
            text_content = self._extract_text_content(
                work,
                paged=paged,
                text_mode=text_mode,
                pdf_extractor=pdf_extractor,
                fallback_to_abstract=fallback_to_abstract,
                text_page_size=text_page_size,
                page_separator=page_separator,
                join_separator=join_separator,
            )
            extra = dict(work.extra)
            if text_mode != "abstract" and work.abstract is not None:
                extra.setdefault("abstract", work.abstract)

            yield ScientificPaperDocument(
                id=work.doc_id,
                title=work.title,
                date=work.date,
                url=work.url,
                source_id=work.source_id,
                authors=list(work.authors) if include_authors else [],
                doi=work.doi,
                extra=extra,
                **text_content.as_dict(),
            )

    def _extract_text_content(
        self,
        work: _ParsedWork,
        *,
        paged: bool,
        text_mode: TextMode,
        pdf_extractor: PdfExtractor | None,
        fallback_to_abstract: bool,
        text_page_size: int | None,
        page_separator: str | None,
        join_separator: str,
    ) -> TextContent:
        if text_mode == "fulltext" and work.fulltext is not None:
            if isinstance(work.fulltext, str):
                return format_text(
                    work.fulltext,
                    paged=paged,
                    page_size=text_page_size,
                    page_separator=page_separator,
                    join_separator=join_separator,
                )
            return format_text(
                pages=work.fulltext,
                paged=paged,
                page_size=text_page_size,
                page_separator=page_separator,
                join_separator=join_separator,
            )

        if text_mode in ("pdf", "fulltext") and work.pdf_url is not None:
            extractor = _resolve_pdf_extractor(pdf_extractor)
            try:
                pdf_bytes = self._client.get_bytes(work.pdf_url)
                extracted = extractor(pdf_bytes)
            except KorpusError:
                if not fallback_to_abstract:
                    raise
            except Exception as exc:
                if not fallback_to_abstract:
                    raise SourceFetchError(
                        f"Failed to extract PDF text for {work.source_id}: {exc}",
                        url=work.pdf_url,
                    ) from exc
            else:
                if isinstance(extracted, str):
                    return format_text(
                        extracted,
                        paged=paged,
                        page_size=text_page_size,
                        page_separator=page_separator,
                        join_separator=join_separator,
                    )
                return format_text(
                    pages=extracted,
                    paged=paged,
                    page_size=text_page_size,
                    page_separator=page_separator,
                    join_separator=join_separator,
                )

        if text_mode in ("pdf", "fulltext") and work.pdf_url is None and not fallback_to_abstract:
            return TextContent(body=None, pages=None)

        return format_text(
            work.abstract,
            paged=paged,
            page_size=text_page_size,
            page_separator=page_separator,
            join_separator=join_separator,
        )


__all__ = [
    "DEFAULT_INITIAL_CURSOR",
    "DEFAULT_MIN_REQUEST_INTERVAL",
    "MAX_PAGE_SIZE",
    "OPENALEX_WORKS_URL",
    "OpenAlexSource",
    "reconstruct_abstract",
]
