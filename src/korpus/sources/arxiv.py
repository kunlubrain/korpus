"""arXiv Atom API data source connector."""

from __future__ import annotations

import datetime as dt
import importlib
import io
import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Self
from urllib.parse import urlparse

import httpx

from korpus.base import DataSource
from korpus.exceptions import KorpusError, SourceFetchError
from korpus.http import HttpClient, RateLimiter
from korpus.models import ScientificPaperDocument
from korpus.pagination import paginate_offset
from korpus.registry import register_source
from korpus.text import TextContent, filter_documents_by_search, format_text

ARXIV_API_URL = "https://export.arxiv.org/api/query"
DEFAULT_MIN_REQUEST_INTERVAL = 3.0

ATOM_NS = "http://www.w3.org/2005/Atom"
OPENSEARCH_NS = "http://a9.com/-/spec/opensearch/1.1/"
ARXIV_NS = "http://arxiv.org/schemas/atom"

VALID_SORT_BY = frozenset({"relevance", "lastUpdatedDate", "submittedDate"})
VALID_SORT_ORDER = frozenset({"ascending", "descending"})

_ARXIV_PREFIX_RE = re.compile(
    r"\b(?:all|ti|au|abs|co|jr|cat|rn|id|submittedDate|lastUpdatedDate):"
)
_ARXIV_OPERATOR_RE = re.compile(r"\b(?:OR|ANDNOT)\b")
_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n")

TextMode = Literal["abstract", "pdf"]
PdfExtractor = Callable[[bytes], str | Sequence[str]]


@dataclass(frozen=True)
class _ArxivEntry:
    """Intermediate parsed representation of an arXiv Atom ``<entry>``."""

    source_id: str
    doc_id: str
    title: str
    date: dt.date | dt.datetime | None
    url: str | None
    pdf_url: str | None
    doi: str | None
    authors: tuple[str, ...]
    abstract: str | None
    extra: dict[str, Any]


@dataclass(frozen=True)
class _ParsedFeedPage:
    """Parsed Atom feed page including OpenSearch pagination metadata."""

    entries: list[_ArxivEntry]
    total_results: int | None
    start_index: int | None
    items_per_page: int | None


def _qname(ns: str, local: str) -> str:
    return f"{{{ns}}}{local}" if ns else local


def _detect_atom_ns(root: ET.Element) -> str:
    if root.tag.startswith("{") and "}" in root.tag:
        return root.tag[1 : root.tag.index("}")]
    return ""


def _element_text(parent: ET.Element, ns: str, tag: str) -> str:
    child = parent.find(_qname(ns, tag))
    if child is None or child.text is None:
        return ""
    return child.text.strip()


def _parse_optional_int(parent: ET.Element, ns: str, tag: str) -> int | None:
    raw = _element_text(parent, ns, tag)
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _normalize_whitespace(text: str | None) -> str:
    if not text:
        return ""
    return " ".join(text.split())


def _normalize_abstract(text: str | None) -> str | None:
    if not text:
        return None
    stripped = text.strip()
    if not stripped:
        return None
    paragraphs = [
        _normalize_whitespace(part)
        for part in _PARAGRAPH_SPLIT_RE.split(stripped)
    ]
    non_empty = [part for part in paragraphs if part]
    if not non_empty:
        return None
    return "\n\n".join(non_empty)


def _extract_arxiv_id(raw_id: str) -> str:
    cleaned = raw_id.strip()
    if "/abs/" in cleaned:
        return cleaned.split("/abs/", 1)[1].strip("/")
    if cleaned.lower().startswith("arxiv:"):
        return cleaned.split(":", 1)[1].strip()
    return cleaned.strip("/")


def _extract_doi_from_url(url: str) -> str | None:
    parsed = urlparse(url)
    if "doi.org" not in parsed.netloc.lower():
        return None
    path = parsed.path.strip("/")
    return path or None


def _parse_arxiv_date(raw: str | None) -> dt.date | dt.datetime | None:
    if not raw:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    try:
        if "T" in cleaned or " " in cleaned:
            return dt.datetime.fromisoformat(cleaned)
        return dt.date.fromisoformat(cleaned)
    except ValueError:
        return None


def _parse_entry(
    entry_el: ET.Element,
    *,
    atom_ns: str,
    request_url: str | None = None,
) -> _ArxivEntry:
    raw_id = _element_text(entry_el, atom_ns, "id")
    title = _normalize_whitespace(_element_text(entry_el, atom_ns, "title"))
    abstract = _normalize_abstract(_element_text(entry_el, atom_ns, "summary"))

    if raw_id.startswith(("http://arxiv.org/api/errors", "https://arxiv.org/api/errors")):
        detail = abstract or title or raw_id
        raise SourceFetchError(f"arXiv API returned an error: {detail}", url=request_url)

    if not raw_id:
        raise SourceFetchError(
            "arXiv Atom entry is missing required <id> element.",
            url=request_url,
        )

    source_id = _extract_arxiv_id(raw_id)
    doc_id = f"arxiv:{source_id}"

    published_raw = _element_text(entry_el, atom_ns, "published")
    updated_raw = _element_text(entry_el, atom_ns, "updated")
    date = _parse_arxiv_date(published_raw or updated_raw)

    abstract_url: str | None = None
    pdf_url: str | None = None
    doi_url: str | None = None

    for link_el in entry_el.findall(_qname(atom_ns, "link")):
        href = (link_el.attrib.get("href") or "").strip()
        if not href:
            continue
        rel = (link_el.attrib.get("rel") or "").strip().lower()
        title_attr = (link_el.attrib.get("title") or "").strip().lower()
        type_attr = (link_el.attrib.get("type") or "").strip().lower()

        if abstract_url is None and (rel == "alternate" or type_attr == "text/html"):
            abstract_url = href
        if pdf_url is None and (title_attr == "pdf" or type_attr == "application/pdf"):
            pdf_url = href
        if doi_url is None and title_attr == "doi":
            doi_url = href

    fallback_url = raw_id if raw_id.startswith(("http://", "https://")) else None
    url = abstract_url or fallback_url or pdf_url

    doi_raw = _element_text(entry_el, ARXIV_NS, "doi")
    doi = doi_raw or (_extract_doi_from_url(doi_url) if doi_url else None)

    extra: dict[str, Any] = {}
    authors = [
        name
        for author_el in entry_el.findall(_qname(atom_ns, "author"))
        if (name := _normalize_whitespace(_element_text(author_el, atom_ns, "name")))
    ]
    if authors:
        extra["authors"] = list(authors)

    categories = [
        term
        for cat_el in entry_el.findall(_qname(atom_ns, "category"))
        if (term := (cat_el.attrib.get("term") or "").strip())
    ]
    if categories:
        extra["categories"] = categories

    primary_cat_el = entry_el.find(_qname(ARXIV_NS, "primary_category"))
    if primary_cat_el is not None:
        primary_cat = (primary_cat_el.attrib.get("term") or "").strip()
        if primary_cat:
            extra["primary_category"] = primary_cat

    comment = _normalize_whitespace(_element_text(entry_el, ARXIV_NS, "comment"))
    if comment:
        extra["comment"] = comment

    journal_ref = _normalize_whitespace(_element_text(entry_el, ARXIV_NS, "journal_ref"))
    if journal_ref:
        extra["journal_ref"] = journal_ref

    if pdf_url:
        extra["pdf_url"] = pdf_url
    if updated_raw:
        extra["updated"] = updated_raw

    return _ArxivEntry(
        source_id=source_id,
        doc_id=doc_id,
        title=title,
        date=date,
        url=url,
        pdf_url=pdf_url,
        doi=doi,
        authors=tuple(authors),
        abstract=abstract,
        extra=extra,
    )


def _parse_atom_feed(xml_text: str, *, url: str | None = None) -> _ParsedFeedPage:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise SourceFetchError(
            f"Failed to parse arXiv Atom XML response: {exc}",
            url=url,
        ) from exc

    atom_ns = _detect_atom_ns(root)
    total_results = _parse_optional_int(root, OPENSEARCH_NS, "totalResults")
    start_index = _parse_optional_int(root, OPENSEARCH_NS, "startIndex")
    items_per_page = _parse_optional_int(root, OPENSEARCH_NS, "itemsPerPage")

    entries = [
        _parse_entry(entry_el, atom_ns=atom_ns, request_url=url)
        for entry_el in root.findall(_qname(atom_ns, "entry"))
    ]
    return _ParsedFeedPage(
        entries=entries,
        total_results=total_results,
        start_index=start_index,
        items_per_page=items_per_page,
    )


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
            raise SourceFetchError(f"Failed to extract text from arXiv PDF: {exc}") from exc

    return _extract_with_pypdf


def _clean_text_param(value: object, *, name: str) -> str | None:
    """Validate an optional non-blank string query or search parameter."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str or None, got {type(value).__name__!r}.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{name} must not be blank when provided.")
    return cleaned


def _format_search_query(query: str, *, param_name: str = "query") -> str:
    stripped = query.strip()
    if not stripped:
        raise ValueError(f"{param_name} must not be blank when provided.")
    if _ARXIV_PREFIX_RE.search(stripped):
        return stripped
    return f"all:{stripped}"


def _has_outer_parens(expr: str) -> bool:
    if not (expr.startswith("(") and expr.endswith(")")):
        return False
    depth = 0
    for idx, ch in enumerate(expr):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and idx < len(expr) - 1:
                return False
    return depth == 0


def _wrap_arxiv_clause(clause: str) -> str:
    if _ARXIV_OPERATOR_RE.search(clause) and not _has_outer_parens(clause):
        return f"({clause})"
    return clause


def _build_search_query(
    *,
    query: str | None,
    default_query: str,
    id_list: str | None,
    search: str | None,
    since_date: dt.date | None,
) -> tuple[str | None, str | None]:
    """Resolve native ``search_query`` or client-side ``search`` fallback.

    Returns ``(search_query, client_search)``. When ``id_list`` is supplied
    without ``query``, arXiv performs an ``id_list``-only lookup without
    ``search_query``, so ``search`` falls back to client-side filtering.
    """
    if id_list is not None and query is None:
        return None, search

    clauses: list[str] = []
    if query is not None:
        clauses.append(_format_search_query(query, param_name="query"))
    elif search is None or default_query != "all:*":
        clauses.append(_format_search_query(default_query, param_name="default_query"))

    if search is not None:
        clauses.append(_format_search_query(search, param_name="search"))

    if since_date is not None:
        clauses.append(f"submittedDate:[{since_date:%Y%m%d}0000 TO 999912312359]")

    if len(clauses) == 1:
        return clauses[0], None
    return " AND ".join(_wrap_arxiv_clause(clause) for clause in clauses), None


def _format_id_list(id_list: str | Sequence[str]) -> str:
    if isinstance(id_list, str):
        items = [part.strip() for part in id_list.split(",") if part.strip()]
    else:
        items = [part.strip() for part in id_list if part.strip()]
    if not items:
        raise ValueError("id_list must contain at least one non-empty arXiv identifier.")
    return ",".join(items)


def _validate_sort_options(sort_by: str | None, sort_order: str | None) -> None:
    if sort_by is not None and sort_by not in VALID_SORT_BY:
        valid = ", ".join(sorted(VALID_SORT_BY))
        raise ValueError(f"sort_by must be one of ({valid}), got {sort_by!r}.")
    if sort_order is not None and sort_order not in VALID_SORT_ORDER:
        valid = ", ".join(sorted(VALID_SORT_ORDER))
        raise ValueError(f"sort_order must be one of ({valid}), got {sort_order!r}.")


def _validate_text_mode(text_mode: str) -> TextMode:
    if text_mode not in ("abstract", "pdf"):
        raise ValueError(f"text_mode must be 'abstract' or 'pdf', got {text_mode!r}.")
    return text_mode  # type: ignore[return-value]


@register_source("arxiv")
class ArxivSource(DataSource):
    """Data source connector for the arXiv Atom API.

    Queries ``export.arxiv.org/api/query`` with offset pagination (``start`` and
    ``max_results``), enforces arXiv's rate-limit spacing by default, and yields
    :class:`~korpus.models.ScientificPaperDocument` instances lazily.
    """

    name: ClassVar[str] = "arxiv"

    def __init__(
        self,
        *,
        base_url: str = ARXIV_API_URL,
        client: HttpClient | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout: float | httpx.Timeout = 30.0,
        user_agent: str | None = None,
        max_retries: int = 3,
        backoff_factor: float = 0.5,
        min_request_interval: float = DEFAULT_MIN_REQUEST_INTERVAL,
        rate_limiter: RateLimiter | None = None,
        page_size: int = 100,
        default_query: str = "all:*",
        sort_by: str | None = None,
        sort_order: str | None = None,
        text_mode: TextMode = "abstract",
        pdf_extractor: PdfExtractor | None = None,
        fallback_to_abstract: bool = True,
        text_page_size: int | None = None,
        page_separator: str | None = "\f",
        join_separator: str = "\n\n",
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if page_size <= 0:
            raise ValueError(f"page_size must be positive, got {page_size}.")
        if text_page_size is not None and text_page_size <= 0:
            raise ValueError(f"text_page_size must be positive, got {text_page_size}.")
        if not default_query.strip():
            raise ValueError("default_query must be a non-empty string.")
        _validate_sort_options(sort_by, sort_order)
        validated_mode = _validate_text_mode(text_mode)

        if client is not None and (transport is not None or rate_limiter is not None):
            raise ValueError(
                "Provide either 'client' or ('transport' / 'rate_limiter'), not both."
            )

        self.base_url = base_url
        self.page_size = page_size
        self.default_query = default_query.strip()
        self.sort_by = sort_by
        self.sort_order = sort_order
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
        """Stream arXiv papers matching ``query`` lazily as an iterator.

        Args:
            query: Search query string. Plain queries without an arXiv field
                prefix (such as ``"transformers"``) are prefixed with ``all:``.
                Structured queries (e.g. ``"cat:cs.CL AND ti:attention"``) are
                passed verbatim. Defaults to ``self.default_query`` unless
                ``id_list`` or ``search`` is supplied.
            paged: When ``False`` (default), populate ``body`` and leave
                ``pages=None``. When ``True``, populate ``pages`` as
                ``list[str]`` and leave ``body=None``.
            since: Optional inclusive lower-bound submission date in
                ``YYYY-MM-DD`` ISO format (or a :class:`datetime.date`). When
                querying via ``search_query``, appends
                ``submittedDate:[YYYYMMDD0000 TO 999912312359]``. In
                ``id_list``-only mode (where ``search_query`` is not used),
                validates ``since`` and returns an empty iterator.
            language: Optional ISO language code (e.g. ``"en"``). Validated
                and ignored because arXiv provides no language filter.
            limit: Maximum number of papers to yield (after any client-side
                filtering), or ``None`` for all pages. ``0`` yields no papers
                without making HTTP requests.
            search: Optional search query string (e.g. ``"thalamus memory"``).
                Integrated into ``search_query`` when querying natively, or
                applied via client-side case-insensitive ``re.search`` over
                ``body``/``pages`` for ``id_list``-only lookups.
            include_authors: When ``True``, populate ``Document.authors`` from
                Atom ``<author><name>`` elements (or ``[]`` if absent); when
                ``False`` (default), leave ``Document.authors`` as ``[]``.
            **kwargs: Optional per-call overrides:
                ``id_list`` (``str | Sequence[str]``), ``start`` (``int``),
                ``page_size`` (``int``), ``sort_by`` (``str``),
                ``sort_order`` (``str``), ``text_mode`` (``"abstract" | "pdf"``),
                ``pdf_extractor`` (callable), ``fallback_to_abstract`` (``bool``),
                ``text_page_size`` (``int | None``), ``page_separator`` (``str | None``),
                ``join_separator`` (``str``).
        """
        self.validate_limit(limit)
        since_date = self.parse_since(since)
        self.normalize_language(language)

        cleaned_query = _clean_text_param(query, name="query")
        cleaned_search = _clean_text_param(search, name="search")

        start_offset = int(kwargs.pop("start", 0))
        if start_offset < 0:
            raise ValueError(f"start must be non-negative, got {start_offset}.")

        page_size = int(kwargs.pop("page_size", self.page_size))
        if page_size <= 0:
            raise ValueError(f"page_size must be positive, got {page_size}.")

        id_list_raw: str | Sequence[str] | None = kwargs.pop("id_list", None)
        id_list = _format_id_list(id_list_raw) if id_list_raw is not None else None

        sort_by: str | None = kwargs.pop("sort_by", self.sort_by)
        sort_order: str | None = kwargs.pop("sort_order", self.sort_order)
        _validate_sort_options(sort_by, sort_order)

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
            raise TypeError(f"Unexpected keyword argument(s) for ArxivSource.stream(): {unknown}")

        search_query, client_search = _build_search_query(
            query=cleaned_query,
            default_query=self.default_query,
            id_list=id_list,
            search=cleaned_search,
            since_date=since_date,
        )

        # id_list-only lookups cannot filter by submittedDate upstream.
        if search_query is None and since_date is not None:
            if client_search is not None:
                return filter_documents_by_search(
                    self.empty_stream(),
                    client_search,
                    limit=limit,
                )
            return self.empty_stream()

        upstream_limit = None if client_search is not None else limit
        documents = self._iter_documents(
            search_query=search_query,
            id_list=id_list,
            start_offset=start_offset,
            page_size=page_size,
            sort_by=sort_by,
            sort_order=sort_order,
            paged=paged,
            limit=upstream_limit,
            include_authors=include_authors,
            text_mode=text_mode,
            pdf_extractor=pdf_extractor,
            fallback_to_abstract=fallback_to_abstract,
            text_page_size=text_page_size,
            page_separator=page_separator,
            join_separator=join_separator,
        )
        if client_search is not None:
            return filter_documents_by_search(documents, client_search, limit=limit)
        return documents

    def _iter_documents(
        self,
        *,
        search_query: str | None,
        id_list: str | None,
        start_offset: int,
        page_size: int,
        sort_by: str | None,
        sort_order: str | None,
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
        total_results: int | None = None
        seen_entries = 0

        def fetch_page(offset: int, batch_limit: int) -> list[_ArxivEntry]:
            nonlocal total_results, seen_entries

            if (
                total_results is not None
                and total_results > 0
                and offset >= total_results
                and seen_entries <= total_results
            ):
                return []

            params: dict[str, Any] = {
                "start": offset,
                "max_results": batch_limit,
            }
            if search_query is not None:
                params["search_query"] = search_query
            if id_list is not None:
                params["id_list"] = id_list
            if sort_by is not None:
                params["sortBy"] = sort_by
            if sort_order is not None:
                params["sortOrder"] = sort_order

            xml_text = self._client.get_text(self.base_url, params=params)
            page = _parse_atom_feed(xml_text, url=self.base_url)
            if page.total_results is not None:
                total_results = page.total_results
            seen_entries += len(page.entries)
            return page.entries

        for entry in paginate_offset(
            fetch_page,
            page_size=page_size,
            start_offset=start_offset,
            limit=limit,
        ):
            text_content = self._extract_text_content(
                entry,
                paged=paged,
                text_mode=text_mode,
                pdf_extractor=pdf_extractor,
                fallback_to_abstract=fallback_to_abstract,
                text_page_size=text_page_size,
                page_separator=page_separator,
                join_separator=join_separator,
            )
            extra = dict(entry.extra)
            if text_mode == "pdf" and entry.abstract is not None:
                extra.setdefault("abstract", entry.abstract)

            yield ScientificPaperDocument(
                id=entry.doc_id,
                title=entry.title,
                date=entry.date,
                url=entry.url,
                source_id=entry.source_id,
                authors=list(entry.authors) if include_authors else [],
                doi=entry.doi,
                extra=extra,
                **text_content.as_dict(),
            )

    def _extract_text_content(
        self,
        entry: _ArxivEntry,
        *,
        paged: bool,
        text_mode: TextMode,
        pdf_extractor: PdfExtractor | None,
        fallback_to_abstract: bool,
        text_page_size: int | None,
        page_separator: str | None,
        join_separator: str,
    ) -> TextContent:
        if text_mode == "pdf":
            extractor = _resolve_pdf_extractor(pdf_extractor)
            pdf_url = entry.pdf_url or f"https://arxiv.org/pdf/{entry.source_id}"
            try:
                pdf_bytes = self._client.get_bytes(pdf_url)
                extracted = extractor(pdf_bytes)
            except KorpusError:
                if not fallback_to_abstract:
                    raise
            except Exception as exc:
                if not fallback_to_abstract:
                    raise SourceFetchError(
                        f"Failed to extract PDF text for {entry.source_id}: {exc}",
                        url=pdf_url,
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

        return format_text(
            entry.abstract,
            paged=paged,
            page_size=text_page_size,
            page_separator=page_separator,
            join_separator=join_separator,
        )


__all__ = [
    "ARXIV_API_URL",
    "DEFAULT_MIN_REQUEST_INTERVAL",
    "ArxivSource",
]
