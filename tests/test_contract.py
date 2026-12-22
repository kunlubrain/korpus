"""Cross-source contract tests for korpus top-level streaming and registry APIs."""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any
from xml.sax.saxutils import escape

import httpx
import pytest

import korpus
import korpus.sources
from korpus import (
    ArxivSource,
    BookDocument,
    DataSource,
    Document,
    GitHubDocument,
    GitHubSource,
    HuggingFaceSource,
    OpenAlexSource,
    ScientificPaperDocument,
    SourceRegistry,
    UnknownSourceError,
    WikimediaSource,
    WikipediaDocument,
    default_registry,
    filter_documents_by_search,
    format_text,
    get_source,
    list_sources,
    register_source,
    stream,
)
from korpus.sources.huggingface import (
    DEFAULT_WIKIPEDIA_SNAPSHOT,
    FINEPDFS_DATASET,
    WIKIPEDIA_DATASET,
)
from korpus.sources.openalex import reconstruct_abstract

_ARXIV_FIXTURE_ENTRIES: list[dict[str, Any]] = [
    {
        "source_id": "2401.00001v1",
        "published": "2024-01-10T09:00:00Z",
        "date": dt.date(2024, 1, 10),
        "title": "Attention Routing in Large Corpora",
        "summary": "First abstract paragraph.\n\nSecond abstract paragraph.",
        "doi": "10.48550/arXiv.2401.00001",
        "authors": ["Alice Researcher", "Bob Scientist"],
    },
    {
        "source_id": "2401.00002v1",
        "published": "2024-01-11T09:00:00Z",
        "date": dt.date(2024, 1, 11),
        "title": "Unified Streaming Interfaces",
        "summary": "Single paragraph summary.",
        "doi": None,
        "authors": ["Carol Theorist"],
    },
    {
        "source_id": "2401.00003v1",
        "published": "2024-01-12T09:00:00Z",
        "date": dt.date(2024, 1, 12),
        "title": "Metadata Only Paper",
        "summary": "   ",
        "doi": None,
        "authors": [],
    },
]

_ARXIV_SUBMITTED_SINCE_RE = re.compile(r"submittedDate:\[(\d{8})\d{4}\s+TO\s+\d+\]")
_ARXIV_ALL_CLAUSE_RE = re.compile(r"all:([^\s()]+(?:\s+[^\s()]+)*?)(?=\s+AND\b|$)")


def _render_arxiv_feed(
    entries: list[dict[str, Any]],
    *,
    total_results: int,
    start_index: int,
) -> str:
    entry_blocks: list[str] = []
    for entry in entries:
        doi_xml = f"\n    <arxiv:doi>{escape(entry['doi'])}</arxiv:doi>" if entry["doi"] else ""
        authors_xml = "".join(
            f"\n    <author><name>{escape(author)}</name></author>"
            for author in entry["authors"]
        )
        entry_id = escape(entry["source_id"])
        entry_blocks.append(
            f"""  <entry>
    <id>http://arxiv.org/abs/{entry_id}</id>
    <published>{escape(entry['published'])}</published>
    <title>{escape(entry['title'])}</title>
    <summary>{escape(entry['summary'])}</summary>{doi_xml}{authors_xml}
    <link href="http://arxiv.org/abs/{entry_id}" rel="alternate" type="text/html"/>
  </entry>"""
        )
    entries_xml = "\n".join(entry_blocks)
    if entries_xml:
        entries_xml = f"\n{entries_xml}"
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <opensearch:totalResults>{total_results}</opensearch:totalResults>
  <opensearch:startIndex>{start_index}</opensearch:startIndex>
  <opensearch:itemsPerPage>{len(entries)}</opensearch:itemsPerPage>{entries_xml}
</feed>
"""


def _filter_arxiv_entries(
    *,
    search_query: str,
    id_list: str,
) -> list[dict[str, Any]]:
    matches = list(_ARXIV_FIXTURE_ENTRIES)
    if id_list:
        allowed = {item.strip() for item in id_list.split(",") if item.strip()}
        matches = [entry for entry in matches if entry["source_id"] in allowed]

    if search_query:
        since_match = _ARXIV_SUBMITTED_SINCE_RE.search(search_query)
        if since_match:
            raw_date = since_match.group(1)
            since_date = dt.date(int(raw_date[:4]), int(raw_date[4:6]), int(raw_date[6:8]))
            matches = [entry for entry in matches if entry["date"] >= since_date]

        terms = [
            term.strip()
            for term in _ARXIV_ALL_CLAUSE_RE.findall(search_query)
            if term.strip() and term.strip() != "*"
        ]
        for term in terms:
            needle = term.lower()
            matches = [
                entry
                for entry in matches
                if needle in entry["title"].lower() or needle in entry["summary"].lower()
            ]
    return matches


_OPENALEX_FIXTURE_WORKS: list[dict[str, Any]] = [
    {
        "id": "https://openalex.org/W1001",
        "doi": "https://doi.org/10.1000/oa.1001",
        "title": "Attention Routing in Large Corpora",
        "publication_date": "2024-01-10",
        "language": "en",
        "authorships": [
            {"author": {"display_name": "Alice Researcher"}},
            {"author": {"display_name": "Bob Scientist"}},
        ],
        "abstract_inverted_index": {"First": [0], "abstract.": [1]},
    },
    {
        "id": "https://openalex.org/W1002",
        "title": "Unified Streaming Interfaces",
        "publication_date": "2024-01-11",
        "language": "fr",
        "authorships": [
            {"author": {"display_name": "Carol Theorist"}},
        ],
        "abstract_inverted_index": {"Second": [0], "abstract.": [1]},
    },
    {
        "id": "https://openalex.org/W1003",
        "title": "Metadata Only Work",
        "publication_date": "2024-01-12",
        "language": "en",
        "abstract_inverted_index": None,
    },
]


def _filter_openalex_works(
    *,
    search_query: str,
    filter_expr: str,
) -> list[dict[str, Any]]:
    matches = list(_OPENALEX_FIXTURE_WORKS)
    if filter_expr:
        for clause in filter_expr.split(","):
            key, _, value = clause.strip().partition(":")
            if key == "from_publication_date" and value:
                since_date = dt.date.fromisoformat(value)
                matches = [
                    work
                    for work in matches
                    if dt.date.fromisoformat(work["publication_date"]) >= since_date
                ]
            elif key == "language" and value:
                matches = [work for work in matches if work.get("language") == value]

    if search_query:
        needle = search_query.strip().lower()
        filtered: list[dict[str, Any]] = []
        for work in matches:
            abstract = reconstruct_abstract(work.get("abstract_inverted_index")) or ""
            if needle in work["title"].lower() or needle in abstract.lower():
                filtered.append(work)
        matches = filtered
    return matches


class NewsDocument(Document):
    """Custom heterogeneous document subclass for mock news articles."""

    outlet: str


class MockNewsSource(DataSource):
    """Custom third-party mock news source obeying the korpus DataSource contract."""

    name = "news"

    def __init__(self, *, outlet: str = "Daily Wire", page_size: int = 2) -> None:
        if page_size <= 0:
            raise ValueError(f"page_size must be positive, got {page_size}.")
        self.outlet = outlet
        self.page_size = page_size
        self.fetch_calls = 0
        self.closed = False
        self._records: list[dict[str, Any]] = [
            {
                "id": "news:news-1",
                "source_id": "news-1",
                "title": "Attention Routing in News Feeds",
                "date": dt.date(2024, 1, 10),
                "language": "en",
                "authors": ["Alice Researcher", "Bob Scientist"],
                "pages": ["First lead paragraph.", "Second paragraph."],
                "url": "https://news.example.org/news-1",
            },
            {
                "id": "news:news-2",
                "source_id": "news-2",
                "title": "Unified Streaming Interfaces",
                "date": dt.date(2024, 1, 11),
                "language": "fr",
                "authors": ["Carol Theorist"],
                "pages": ["Single news summary."],
                "url": "https://news.example.org/news-2",
            },
            {
                "id": "news:news-3",
                "source_id": "news-3",
                "title": "Metadata Only Bulletin",
                "date": dt.date(2024, 1, 12),
                "language": "en",
                "authors": [],
                "pages": None,
                "url": "https://news.example.org/news-3",
            },
        ]

    def close(self) -> None:
        self.closed = True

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
    ) -> Iterator[NewsDocument]:
        self.validate_limit(limit)
        since_date = self.parse_since(since)
        normalized_language = self.normalize_language(language)
        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise TypeError(
                f"Unexpected keyword argument(s) for MockNewsSource.stream(): {unknown}"
            )

        if query is not None and not query.strip():
            raise ValueError("query must not be blank when provided.")

        def _iter_records() -> Iterator[NewsDocument]:
            if limit == 0:
                return
            matching = [
                record
                for record in self._records
                if (query is None or query.lower() in record["title"].lower())
                and (since_date is None or record["date"] >= since_date)
                and (normalized_language is None or record["language"] == normalized_language)
            ]
            for start in range(0, len(matching), self.page_size):
                self.fetch_calls += 1
                batch = matching[start : start + self.page_size]
                for record in batch:
                    text = format_text(pages=record["pages"], paged=paged)
                    authors = list(record["authors"]) if include_authors else []
                    yield NewsDocument(
                        id=record["id"],
                        source_id=record["source_id"],
                        title=record["title"],
                        date=record["date"],
                        url=record["url"],
                        authors=authors,
                        outlet=self.outlet,
                        extra={"outlet": self.outlet, "language": record["language"]},
                        **text.as_dict(),
                    )

        return filter_documents_by_search(_iter_records(), search, limit=limit)


@dataclass
class ContractHarness:
    """Per-source fixture state used by cross-source contract tests."""

    source_name: str
    expected_doc_type: type[Document]
    expected_ids: list[str]
    query_match: str
    expected_match_ids: list[str]
    supports_language_filter: bool
    expected_en_ids: list[str]
    search_term: str
    expected_search_ids: list[str]
    source_kwargs: dict[str, Any]
    get_fetch_count: Callable[[], int]
    reset_fetch_count: Callable[[], None]
    expected_fr_ids: list[str] | None = None


@pytest.fixture(
    params=[
        "arxiv",
        "openalex",
        "wikimedia",
        "huggingface-wikipedia",
        "huggingface-books",
        "news",
    ]
)
def contract_source(request: pytest.FixtureRequest) -> Iterator[ContractHarness]:
    """Provide a uniform test harness for each built-in and custom source."""
    source_name: str = request.param
    fetch_count = 0

    def reset_count() -> None:
        nonlocal fetch_count
        fetch_count = 0

    if source_name == "arxiv":

        def arxiv_handler(http_request: httpx.Request) -> httpx.Response:
            nonlocal fetch_count
            fetch_count += 1
            search_query = http_request.url.params.get("search_query", "")
            id_list = http_request.url.params.get("id_list", "")
            start = int(http_request.url.params.get("start", "0"))
            max_results = int(http_request.url.params.get("max_results", "10"))
            matched = _filter_arxiv_entries(search_query=search_query, id_list=id_list)
            page_entries = matched[start : start + max_results]
            body = _render_arxiv_feed(
                page_entries,
                total_results=len(matched),
                start_index=start,
            )
            return httpx.Response(200, text=body)

        all_ids = [
            "arxiv:2401.00001v1",
            "arxiv:2401.00002v1",
            "arxiv:2401.00003v1",
        ]
        yield ContractHarness(
            source_name="arxiv",
            expected_doc_type=ScientificPaperDocument,
            expected_ids=all_ids,
            query_match="attention",
            expected_match_ids=["arxiv:2401.00001v1"],
            supports_language_filter=False,
            expected_en_ids=all_ids,
            search_term="first",
            expected_search_ids=["arxiv:2401.00001v1"],
            source_kwargs={
                "transport": httpx.MockTransport(arxiv_handler),
                "min_request_interval": 0.0,
                "page_size": 2,
            },
            get_fetch_count=lambda: fetch_count,
            reset_fetch_count=reset_count,
        )
        return

    if source_name == "openalex":

        def openalex_handler(http_request: httpx.Request) -> httpx.Response:
            nonlocal fetch_count
            fetch_count += 1
            search_query = http_request.url.params.get("search", "")
            filter_expr = http_request.url.params.get("filter", "")
            cursor = http_request.url.params.get("cursor", "*")
            per_page = int(http_request.url.params.get("per-page", "10"))
            offset = 0 if cursor == "*" else int(cursor.split("-", 1)[1])
            matched = _filter_openalex_works(
                search_query=search_query,
                filter_expr=filter_expr,
            )
            page_works = matched[offset : offset + per_page]
            next_offset = offset + len(page_works)
            next_cursor = f"cursor-{next_offset}" if next_offset < len(matched) else None
            payload: dict[str, Any] = {
                "meta": {"count": len(matched), "next_cursor": next_cursor},
                "results": page_works,
            }
            return httpx.Response(200, json=payload)

        yield ContractHarness(
            source_name="openalex",
            expected_doc_type=ScientificPaperDocument,
            expected_ids=[
                "openalex:W1001",
                "openalex:W1002",
                "openalex:W1003",
            ],
            query_match="attention",
            expected_match_ids=["openalex:W1001"],
            supports_language_filter=True,
            expected_en_ids=["openalex:W1001", "openalex:W1003"],
            search_term="first",
            expected_search_ids=["openalex:W1001"],
            source_kwargs={
                "transport": httpx.MockTransport(openalex_handler),
                "min_request_interval": 0.0,
                "page_size": 2,
            },
            get_fetch_count=lambda: fetch_count,
            reset_fetch_count=reset_count,
        )
        return

    if source_name == "wikimedia":
        wiki_pages: dict[str, list[dict[str, Any]]] = {
            "en": [
                {
                    "pageid": 1001,
                    "ns": 0,
                    "title": "Attention Routing in Large Corpora",
                    "extract": "First wiki section.\fSecond wiki section.",
                    "fullurl": "https://en.wikipedia.org/wiki/Attention_Routing_in_Large_Corpora",
                    "revisions": [
                        {
                            "revid": 5001,
                            "timestamp": "2024-01-10T09:00:00Z",
                            "user": "Alice Researcher",
                        },
                    ],
                    "contributors": [
                        {"userid": 1, "name": "Alice Researcher"},
                        {"userid": 2, "name": "Bob Scientist"},
                    ],
                },
                {
                    "pageid": 1002,
                    "ns": 0,
                    "title": "Unified Streaming Interfaces",
                    "extract": "Second wiki summary.",
                    "fullurl": "https://en.wikipedia.org/wiki/Unified_Streaming_Interfaces",
                    "revisions": [
                        {
                            "revid": 5002,
                            "timestamp": "2024-01-11T09:00:00Z",
                            "user": "Carol Theorist",
                        }
                    ],
                },
                {
                    "pageid": 1003,
                    "ns": 0,
                    "title": "Zero-Extract Metadata Article",
                    "extract": "   ",
                    "fullurl": "https://en.wikipedia.org/wiki/Zero-Extract_Metadata_Article",
                    "revisions": [
                        {"revid": 5003, "timestamp": "2024-01-12T09:00:00Z"}
                    ],
                },
            ],
            "fr": [
                {
                    "pageid": 1002,
                    "ns": 0,
                    "title": "Interfaces de streaming unifiées",
                    "extract": "Résumé wiki en français.",
                    "fullurl": "https://fr.wikipedia.org/wiki/Interfaces_de_streaming_unifiées",
                    "revisions": [
                        {
                            "revid": 6002,
                            "timestamp": "2024-01-11T09:00:00Z",
                            "user": "Carol Theorist",
                        }
                    ],
                }
            ],
        }

        def wikimedia_handler(http_request: httpx.Request) -> httpx.Response:
            nonlocal fetch_count
            fetch_count += 1
            lang = http_request.url.host.split(".", 1)[0]
            lang_pages = wiki_pages.get(lang, [])
            generator = http_request.url.params.get("generator", "allpages")
            if generator == "search":
                needle = http_request.url.params.get("gsrsearch", "").strip().lower()
                offset = int(http_request.url.params.get("gsroffset", "0"))
                batch_limit = int(http_request.url.params.get("gsrlimit", "10"))
                matched = [
                    p
                    for p in lang_pages
                    if needle in p["title"].lower()
                    or needle in str(p.get("extract", "")).lower()
                ]
                batch = matched[offset : offset + batch_limit]
                next_offset = offset + len(batch)
                payload: dict[str, Any] = {"batchcomplete": True}
                if batch:
                    payload["query"] = {"pages": batch}
                if next_offset < len(matched):
                    payload["continue"] = {"gsroffset": next_offset, "continue": "-||"}
                return httpx.Response(200, json=payload)

            gapcontinue = http_request.url.params.get("gapcontinue")
            batch_limit = int(http_request.url.params.get("gaplimit", "10"))
            start_idx = 0
            if gapcontinue is not None:
                for idx, item in enumerate(lang_pages):
                    if item["title"] >= gapcontinue:
                        start_idx = idx
                        break
                else:
                    start_idx = len(lang_pages)
            batch = lang_pages[start_idx : start_idx + batch_limit]
            next_idx = start_idx + len(batch)
            payload = {"batchcomplete": True}
            if batch:
                payload["query"] = {"pages": batch}
            if next_idx < len(lang_pages):
                payload["continue"] = {
                    "gapcontinue": lang_pages[next_idx]["title"],
                    "continue": "gapcontinue||",
                }
            return httpx.Response(200, json=payload)

        en_ids = ["wikimedia:en:1001", "wikimedia:en:1002", "wikimedia:en:1003"]
        yield ContractHarness(
            source_name="wikimedia",
            expected_doc_type=WikipediaDocument,
            expected_ids=en_ids,
            query_match="attention",
            expected_match_ids=["wikimedia:en:1001"],
            supports_language_filter=True,
            expected_en_ids=en_ids,
            expected_fr_ids=["wikimedia:fr:1002"],
            search_term="first",
            expected_search_ids=["wikimedia:en:1001"],
            source_kwargs={
                "transport": httpx.MockTransport(wikimedia_handler),
                "min_request_interval": 0.0,
                "page_size": 2,
            },
            get_fetch_count=lambda: fetch_count,
            reset_fetch_count=reset_count,
        )
        return

    if source_name == "huggingface-wikipedia":
        hf_wiki_rows: dict[tuple[str, str, str], list[dict[str, Any]]] = {
            (WIKIPEDIA_DATASET, f"{DEFAULT_WIKIPEDIA_SNAPSHOT}.en", "train"): [
                {
                    "row_idx": 0,
                    "row": {
                        "id": "1001",
                        "title": "Attention Routing in Large Corpora",
                        "text": "First wiki section.\fSecond wiki section.",
                        "url": "https://en.wikipedia.org/wiki/Attention_Routing_in_Large_Corpora",
                        "timestamp": "2024-01-10T09:00:00Z",
                        "revid": 5001,
                        "contributors": [
                            {"userid": 1, "name": "Alice Researcher"},
                            {"userid": 2, "name": "Bob Scientist"},
                        ],
                    },
                },
                {
                    "row_idx": 1,
                    "row": {
                        "id": "1002",
                        "title": "Unified Streaming Interfaces",
                        "text": "Second wiki summary.",
                        "url": "https://en.wikipedia.org/wiki/Unified_Streaming_Interfaces",
                        "timestamp": "2024-01-11T09:00:00Z",
                        "revid": 5002,
                        "authors": ["Carol Theorist"],
                    },
                },
                {
                    "row_idx": 2,
                    "row": {
                        "id": "1003",
                        "title": "Zero-Extract Metadata Article",
                        "text": "   ",
                        "url": "https://en.wikipedia.org/wiki/Zero-Extract_Metadata_Article",
                        "timestamp": "2024-01-12T09:00:00Z",
                        "revid": 5003,
                    },
                },
            ],
            (WIKIPEDIA_DATASET, f"{DEFAULT_WIKIPEDIA_SNAPSHOT}.fr", "train"): [
                {
                    "row_idx": 0,
                    "row": {
                        "id": "1002",
                        "title": "Interfaces de streaming unifiées",
                        "text": "Résumé wiki en français.",
                        "url": "https://fr.wikipedia.org/wiki/Interfaces_de_streaming_unifiées",
                        "timestamp": "2024-01-11T09:00:00Z",
                        "revid": 6002,
                        "authors": ["Carol Theorist"],
                    },
                }
            ],
        }

        def hf_wiki_handler(http_request: httpx.Request) -> httpx.Response:
            nonlocal fetch_count
            fetch_count += 1
            path = http_request.url.path
            params = http_request.url.params
            dataset = params.get("dataset", "")
            config = params.get("config", "")
            split = params.get("split", "")
            all_rows = hf_wiki_rows.get((dataset, config, split), [])

            if path == "/search":
                needle = params.get("query", "").strip().lower()
                matched = [
                    entry
                    for entry in all_rows
                    if needle in str(entry["row"].get("title", "")).lower()
                    or needle in str(entry["row"].get("text", "")).lower()
                ]
            elif path == "/rows":
                matched = list(all_rows)
            else:
                return httpx.Response(404, json={"error": f"Unknown endpoint {path}"})

            offset = int(params.get("offset", "0"))
            length = int(params.get("length", "20"))
            batch = matched[offset : offset + length]
            return httpx.Response(
                200,
                json={
                    "rows": batch,
                    "num_rows_total": len(matched),
                    "num_rows_per_page": length,
                    "partial": False,
                },
            )

        hf_wiki_en_ids = [
            "huggingface:wikipedia:en:1001",
            "huggingface:wikipedia:en:1002",
            "huggingface:wikipedia:en:1003",
        ]
        yield ContractHarness(
            source_name="huggingface",
            expected_doc_type=WikipediaDocument,
            expected_ids=hf_wiki_en_ids,
            query_match="attention",
            expected_match_ids=["huggingface:wikipedia:en:1001"],
            supports_language_filter=True,
            expected_en_ids=hf_wiki_en_ids,
            expected_fr_ids=["huggingface:wikipedia:fr:1002"],
            search_term="first",
            expected_search_ids=["huggingface:wikipedia:en:1001"],
            source_kwargs={
                "content_type": "wikipedia",
                "transport": httpx.MockTransport(hf_wiki_handler),
                "min_request_interval": 0.0,
                "page_size": 2,
            },
            get_fetch_count=lambda: fetch_count,
            reset_fetch_count=reset_count,
        )
        return

    if source_name == "huggingface-books":
        hf_book_rows: dict[tuple[str, str, str], list[dict[str, Any]]] = {
            (FINEPDFS_DATASET, "eng_Latn", "train"): [
                {
                    "row_idx": 0,
                    "row": {
                        "id": "book-1",
                        "title": "Attention Routing in Large Corpora",
                        "pages": ["First book chapter.", "Second book chapter."],
                        "url": "https://example.org/books/book-1.pdf",
                        "date": "2024-01-10T09:00:00Z",
                        "isbn": "978-0-00-000001-1",
                        "publisher": "Corpus Press",
                        "authors": ["Alice Researcher", "Bob Scientist"],
                    },
                },
                {
                    "row_idx": 1,
                    "row": {
                        "id": "book-2",
                        "title": "Unified Streaming Interfaces",
                        "text": "Second book summary.",
                        "url": "https://example.org/books/book-2.pdf",
                        "date": "2024-01-11T09:00:00Z",
                        "publisher": "Corpus Press",
                        "authors": ["Carol Theorist"],
                    },
                },
                {
                    "row_idx": 2,
                    "row": {
                        "id": "book-3",
                        "title": "Zero-Extract Metadata Book",
                        "text": "   ",
                        "url": "https://example.org/books/book-3.pdf",
                        "date": "2024-01-12T09:00:00Z",
                    },
                },
            ],
            (FINEPDFS_DATASET, "fra_Latn", "train"): [
                {
                    "row_idx": 0,
                    "row": {
                        "id": "book-fr-1",
                        "title": "Interfaces de streaming unifiées",
                        "text": "Résumé du livre en français.",
                        "url": "https://example.org/books/book-fr-1.pdf",
                        "date": "2024-01-11T09:00:00Z",
                        "authors": ["Carol Theorist"],
                    },
                }
            ],
        }

        def hf_books_handler(http_request: httpx.Request) -> httpx.Response:
            nonlocal fetch_count
            path = http_request.url.path
            params = http_request.url.params
            dataset = params.get("dataset", "")

            if path == "/splits":
                if dataset != FINEPDFS_DATASET:
                    return httpx.Response(404, json={"error": f"Dataset {dataset} not found"})
                return httpx.Response(
                    200,
                    json={
                        "splits": [
                            {"dataset": FINEPDFS_DATASET, "config": "eng_Latn", "split": "train"},
                            {"dataset": FINEPDFS_DATASET, "config": "fra_Latn", "split": "train"},
                        ],
                        "pending": [],
                        "failed": [],
                    },
                )

            fetch_count += 1
            config = params.get("config", "")
            split = params.get("split", "")
            all_rows = hf_book_rows.get((dataset, config, split), [])

            if path == "/search":
                needle = params.get("query", "").strip().lower()
                matched = [
                    entry
                    for entry in all_rows
                    if needle in str(entry["row"].get("title", "")).lower()
                    or needle in str(entry["row"].get("text", "")).lower()
                    or any(needle in p.lower() for p in entry["row"].get("pages", []))
                ]
            elif path == "/rows":
                matched = list(all_rows)
            else:
                return httpx.Response(404, json={"error": f"Unknown endpoint {path}"})

            offset = int(params.get("offset", "0"))
            length = int(params.get("length", "20"))
            batch = matched[offset : offset + length]
            return httpx.Response(
                200,
                json={
                    "rows": batch,
                    "num_rows_total": len(matched),
                    "num_rows_per_page": length,
                    "partial": False,
                },
            )

        hf_book_en_ids = [
            f"huggingface:{FINEPDFS_DATASET}:eng_Latn:book-1",
            f"huggingface:{FINEPDFS_DATASET}:eng_Latn:book-2",
            f"huggingface:{FINEPDFS_DATASET}:eng_Latn:book-3",
        ]
        yield ContractHarness(
            source_name="huggingface",
            expected_doc_type=BookDocument,
            expected_ids=hf_book_en_ids,
            query_match="attention",
            expected_match_ids=[hf_book_en_ids[0]],
            supports_language_filter=True,
            expected_en_ids=hf_book_en_ids,
            expected_fr_ids=[f"huggingface:{FINEPDFS_DATASET}:fra_Latn:book-fr-1"],
            search_term="first",
            expected_search_ids=[hf_book_en_ids[0]],
            source_kwargs={
                "content_type": "books",
                "transport": httpx.MockTransport(hf_books_handler),
                "min_request_interval": 0.0,
                "page_size": 2,
            },
            get_fetch_count=lambda: fetch_count,
            reset_fetch_count=reset_count,
        )
        return

    created_sources: list[MockNewsSource] = []

    def news_factory(**kwargs: Any) -> MockNewsSource:
        instance = MockNewsSource(**kwargs)
        created_sources.append(instance)
        return instance

    def reset_news_count() -> None:
        for src in created_sources:
            src.fetch_calls = 0

    register_source("news", news_factory, overwrite=True)
    try:
        yield ContractHarness(
            source_name="news",
            expected_doc_type=NewsDocument,
            expected_ids=["news:news-1", "news:news-2", "news:news-3"],
            query_match="attention",
            expected_match_ids=["news:news-1"],
            supports_language_filter=True,
            expected_en_ids=["news:news-1", "news:news-3"],
            search_term="first",
            expected_search_ids=["news:news-1"],
            source_kwargs={"outlet": "Contract Gazette", "page_size": 2},
            get_fetch_count=lambda: sum(src.fetch_calls for src in created_sources),
            reset_fetch_count=reset_news_count,
        )
    finally:
        if "news" in default_registry:
            default_registry.unregister_source("news")


def test_top_level_public_api_exports() -> None:
    """Verify required public symbols are exported at top-level korpus and korpus.sources."""
    expected_symbols = {
        "ArxivSource",
        "BookDocument",
        "DataSource",
        "Document",
        "GitHubDocument",
        "GitHubSource",
        "HuggingFaceSource",
        "OpenAlexSource",
        "ScientificPaperDocument",
        "WikimediaSource",
        "WikipediaDocument",
        "get_source",
        "list_sources",
        "register_source",
        "stream",
    }
    assert expected_symbols.issubset(set(korpus.__all__))
    assert list_sources() == ["arxiv", "github", "huggingface", "openalex", "wikimedia"]
    assert korpus.list_sources() == ["arxiv", "github", "huggingface", "openalex", "wikimedia"]

    expected_sources = {
        "ArxivSource",
        "GitHubSource",
        "HuggingFaceSource",
        "OpenAlexSource",
        "WikimediaSource",
    }
    assert expected_sources.issubset(set(korpus.sources.__all__))
    assert korpus.ArxivSource is ArxivSource is korpus.sources.ArxivSource
    assert korpus.GitHubSource is GitHubSource is korpus.sources.GitHubSource
    assert korpus.HuggingFaceSource is HuggingFaceSource is korpus.sources.HuggingFaceSource
    assert korpus.OpenAlexSource is OpenAlexSource is korpus.sources.OpenAlexSource
    assert korpus.WikimediaSource is WikimediaSource is korpus.sources.WikimediaSource
    assert korpus.BookDocument is BookDocument
    assert korpus.Document is Document
    assert korpus.GitHubDocument is GitHubDocument
    assert korpus.ScientificPaperDocument is ScientificPaperDocument
    assert korpus.WikipediaDocument is WikipediaDocument
    assert korpus.DataSource is DataSource
    assert korpus.get_source is get_source
    assert korpus.list_sources is list_sources
    assert korpus.register_source is register_source
    assert korpus.stream is stream


def test_contract_registered_discovery_and_instantiation(
    contract_source: ContractHarness,
) -> None:
    """Every source is discoverable via list_sources() and resolves via get_source()."""
    assert contract_source.source_name in list_sources()
    source = get_source(contract_source.source_name, **contract_source.source_kwargs)
    assert isinstance(source, DataSource)
    close_fn = getattr(source, "close", None)
    if callable(close_fn):
        close_fn()


@pytest.mark.parametrize("paged", [False, True])
def test_contract_stream_paged_modes_and_schema(
    contract_source: ContractHarness,
    paged: bool,
) -> None:
    """All sources yield consistent schemas and enforce body/pages mutual exclusivity."""
    contract_source.reset_fetch_count()

    doc_iter = stream(
        contract_source.source_name,
        paged=paged,
        source_kwargs=contract_source.source_kwargs,
    )
    assert isinstance(doc_iter, Iterator)
    # Streaming must remain lazy until iteration begins.
    assert contract_source.get_fetch_count() == 0

    docs = list(doc_iter)
    assert [doc.id for doc in docs] == contract_source.expected_ids
    assert contract_source.get_fetch_count() == 2

    for doc in docs:
        assert isinstance(doc, Document)
        assert isinstance(doc, contract_source.expected_doc_type)
        assert isinstance(doc.id, str) and doc.id
        assert isinstance(doc.title, str) and doc.title
        assert doc.date is None or isinstance(doc.date, dt.date | dt.datetime)
        assert doc.source_id is None or isinstance(doc.source_id, str)
        assert doc.authors == []
        assert isinstance(doc.extra, dict)
        # Mutual exclusivity always holds, including Pydantic round-trip.
        assert not (doc.body is not None and doc.pages is not None)
        round_tripped = contract_source.expected_doc_type.model_validate(doc.model_dump())
        assert round_tripped == doc

    # First two fixture records have text; third record has no text.
    for text_doc in docs[:2]:
        if paged:
            assert text_doc.body is None
            assert isinstance(text_doc.pages, list)
            assert len(text_doc.pages) >= 1
            assert all(isinstance(page, str) and page for page in text_doc.pages)
        else:
            assert isinstance(text_doc.body, str) and text_doc.body
            assert text_doc.pages is None

    metadata_only_doc = docs[2]
    assert metadata_only_doc.body is None
    assert metadata_only_doc.pages is None


def test_contract_paged_and_unpaged_yield_identical_metadata(
    contract_source: ContractHarness,
) -> None:
    """Switching paged=False vs paged=True preserves document identity and metadata."""
    unpaged_docs = list(
        stream(
            contract_source.source_name,
            paged=False,
            source_kwargs=contract_source.source_kwargs,
        )
    )
    paged_docs = list(
        stream(
            contract_source.source_name,
            paged=True,
            source_kwargs=contract_source.source_kwargs,
        )
    )

    assert len(unpaged_docs) == len(paged_docs)
    for unpaged_doc, paged_doc in zip(unpaged_docs, paged_docs, strict=True):
        assert unpaged_doc.id == paged_doc.id
        assert unpaged_doc.title == paged_doc.title
        assert unpaged_doc.date == paged_doc.date
        assert unpaged_doc.url == paged_doc.url
        assert unpaged_doc.source_id == paged_doc.source_id
        assert unpaged_doc.authors == paged_doc.authors
        assert unpaged_doc.extra == paged_doc.extra


@pytest.mark.parametrize("paged", [False, True])
def test_contract_top_level_stream_matches_get_source_stream(
    contract_source: ContractHarness,
    paged: bool,
) -> None:
    """korpus.stream(...) produces identical documents to get_source(...).stream(...)."""
    via_helper = list(
        stream(
            contract_source.source_name,
            contract_source.query_match,
            paged=paged,
            limit=1,
            source_kwargs=contract_source.source_kwargs,
        )
    )
    source = get_source(contract_source.source_name, **contract_source.source_kwargs)
    try:
        via_source = list(source.stream(contract_source.query_match, paged=paged, limit=1))
    finally:
        close_fn = getattr(source, "close", None)
        if callable(close_fn):
            close_fn()

    assert via_helper == via_source
    assert [doc.id for doc in via_helper] == contract_source.expected_match_ids


@pytest.mark.parametrize("paged", [False, True])
def test_contract_limit_and_empty_query_behavior(
    contract_source: ContractHarness,
    paged: bool,
) -> None:
    """All sources honor limit=0, limit=1, early page stop, negative limit, and empty results."""
    contract_source.reset_fetch_count()
    assert (
        list(
            stream(
                contract_source.source_name,
                paged=paged,
                limit=0,
                source_kwargs=contract_source.source_kwargs,
            )
        )
        == []
    )
    assert contract_source.get_fetch_count() == 0

    limited = list(
        stream(
            contract_source.source_name,
            paged=paged,
            limit=1,
            source_kwargs=contract_source.source_kwargs,
        )
    )
    assert [doc.id for doc in limited] == contract_source.expected_ids[:1]
    assert contract_source.get_fetch_count() == 1

    all_docs = list(
        stream(
            contract_source.source_name,
            paged=paged,
            limit=None,
            source_kwargs=contract_source.source_kwargs,
        )
    )
    assert [doc.id for doc in all_docs] == contract_source.expected_ids

    capped = list(
        stream(
            contract_source.source_name,
            paged=paged,
            limit=2,
            source_kwargs=contract_source.source_kwargs,
        )
    )
    assert [doc.id for doc in capped] == contract_source.expected_ids[:2]

    contract_source.reset_fetch_count()
    empty = list(
        stream(
            contract_source.source_name,
            "nonexistent",
            paged=paged,
            source_kwargs=contract_source.source_kwargs,
        )
    )
    assert empty == []

    with pytest.raises(ValueError, match="non-negative"):
        stream(
            contract_source.source_name,
            paged=paged,
            limit=-1,
            source_kwargs=contract_source.source_kwargs,
        )


def test_stream_helper_lifecycle_error_handling_and_custom_registry() -> None:
    """korpus.stream validates inputs eagerly, supports custom registries, and closes sources."""
    with pytest.raises(UnknownSourceError, match="missing_source"):
        stream("missing_source")

    with pytest.raises(TypeError, match="source_kwargs must be a mapping"):
        stream("arxiv", source_kwargs=["invalid"])  # type: ignore[arg-type]

    custom_registry = SourceRegistry()
    created: list[MockNewsSource] = []

    @custom_registry.register_source("news")
    def _build_news(**kwargs: Any) -> MockNewsSource:
        src = MockNewsSource(**kwargs)
        created.append(src)
        return src

    # Normal exhaustion closes the source.
    docs = list(
        stream(
            "news",
            paged=True,
            limit=2,
            source_kwargs={"outlet": "Custom Registry News"},
            registry=custom_registry,
        )
    )
    assert len(docs) == 2
    assert isinstance(docs[0], NewsDocument)
    assert docs[0].outlet == "Custom Registry News"
    assert created[0].closed is True

    # Closing an unexhausted iterator also closes the underlying source.
    partial_iter = stream("news", registry=custom_registry)
    first_doc = next(partial_iter)
    assert first_doc.id == "news:news-1"
    assert created[1].closed is False
    partial_iter.close()  # type: ignore[attr-defined]
    assert created[1].closed is True

    # Eager stream() validation errors still close the instantiated source.
    with pytest.raises(ValueError, match="non-negative"):
        stream("news", limit=-2, registry=custom_registry)
    assert created[2].closed is True


def test_contract_since_filtering_and_unsupported_fallback(
    contract_source: ContractHarness,
) -> None:
    """since filters by date across sources and returns empty when unsupported."""
    since_two = list(
        stream(
            contract_source.source_name,
            since="2024-01-11",
            source_kwargs=contract_source.source_kwargs,
        )
    )
    assert [doc.id for doc in since_two] == contract_source.expected_ids[1:]

    since_one = list(
        stream(
            contract_source.source_name,
            since=dt.date(2024, 1, 12),
            source_kwargs=contract_source.source_kwargs,
        )
    )
    assert [doc.id for doc in since_one] == contract_source.expected_ids[2:]

    since_future = list(
        stream(
            contract_source.source_name,
            since="2099-01-01",
            source_kwargs=contract_source.source_kwargs,
        )
    )
    assert since_future == []

    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        list(
            stream(
                contract_source.source_name,
                since="2024/01/11",
                source_kwargs=contract_source.source_kwargs,
            )
        )


def test_contract_since_unsupported_returns_empty_without_fetching() -> None:
    """Sources without a date filter return [] when since is supplied."""
    arxiv_requests: list[httpx.Request] = []

    def arxiv_handler(http_request: httpx.Request) -> httpx.Response:
        arxiv_requests.append(http_request)
        return httpx.Response(
            200,
            text=_render_arxiv_feed(
                _ARXIV_FIXTURE_ENTRIES,
                total_results=len(_ARXIV_FIXTURE_ENTRIES),
                start_index=0,
            ),
        )

    # arXiv id_list-only lookups cannot filter by submittedDate upstream.
    arxiv_empty = list(
        stream(
            "arxiv",
            id_list=["2401.00001v1", "2401.00002v1"],
            since="2024-01-11",
            source_kwargs={
                "transport": httpx.MockTransport(arxiv_handler),
                "min_request_interval": 0.0,
            },
        )
    )
    assert arxiv_empty == []
    assert arxiv_requests == []

    # Custom DataSource without date filtering returns empty_stream().
    custom_registry = SourceRegistry()

    @custom_registry.register_source("undated")
    class UndatedSource(DataSource):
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
            self.validate_limit(limit)
            self.normalize_language(language)
            if self.parse_since(since) is not None:
                return self.empty_stream()
            return iter([Document(id="undated:1", title="Undated Doc", body="Some text.")])

    assert [d.id for d in stream("undated", registry=custom_registry)] == ["undated:1"]
    assert list(stream("undated", since="2024-01-01", registry=custom_registry)) == []

    # Wikimedia with include_revisions=False cannot filter by date and yields [] without fetching.
    wiki_requests: list[httpx.Request] = []

    def wiki_noop_handler(req: httpx.Request) -> httpx.Response:
        wiki_requests.append(req)
        return httpx.Response(200, json={})

    wiki_empty = list(
        stream(
            "wikimedia",
            since="2024-01-11",
            include_revisions=False,
            source_kwargs={
                "transport": httpx.MockTransport(wiki_noop_handler),
                "min_request_interval": 0.0,
            },
        )
    )
    assert wiki_empty == []
    assert wiki_requests == []

    # HuggingFace with include_dates=False yields [] without fetching; undated datasets yield [].
    hf_requests: list[httpx.Request] = []

    def hf_undated_handler(http_request: httpx.Request) -> httpx.Response:
        hf_requests.append(http_request)
        return httpx.Response(
            200,
            json={
                "rows": [
                    {
                        "row_idx": 0,
                        "row": {"id": "1", "title": "Undated HF Row", "text": "No date column."},
                    }
                ],
                "num_rows_total": 1,
                "features": [
                    {"name": "id", "type": {"dtype": "string"}},
                    {"name": "title", "type": {"dtype": "string"}},
                    {"name": "text", "type": {"dtype": "string"}},
                ],
            },
        )

    hf_no_dates = list(
        stream(
            "huggingface",
            since="2024-01-11",
            include_dates=False,
            source_kwargs={
                "transport": httpx.MockTransport(hf_undated_handler),
                "min_request_interval": 0.0,
            },
        )
    )
    assert hf_no_dates == []
    assert hf_requests == []

    hf_undated_ds = list(
        stream(
            "huggingface",
            since="2024-01-11",
            source_kwargs={
                "transport": httpx.MockTransport(hf_undated_handler),
                "min_request_interval": 0.0,
            },
        )
    )
    assert hf_undated_ds == []
    assert len(hf_requests) == 1


def test_contract_language_filtering_and_unsupported_ignore(
    contract_source: ContractHarness,
) -> None:
    """language filters where supported and is ignored (returns all) when unsupported."""
    en_docs = list(
        stream(
            contract_source.source_name,
            language="en",
            source_kwargs=contract_source.source_kwargs,
        )
    )
    assert [doc.id for doc in en_docs] == contract_source.expected_en_ids

    fr_docs = list(
        stream(
            contract_source.source_name,
            language=" FR ",
            source_kwargs=contract_source.source_kwargs,
        )
    )
    if contract_source.supports_language_filter:
        expected_fr = (
            contract_source.expected_fr_ids
            if contract_source.expected_fr_ids is not None
            else contract_source.expected_ids[1:2]
        )
        assert [doc.id for doc in fr_docs] == expected_fr
        assert (
            list(
                stream(
                    contract_source.source_name,
                    language="es",
                    source_kwargs=contract_source.source_kwargs,
                )
            )
            == []
        )
    else:
        assert [doc.id for doc in fr_docs] == contract_source.expected_ids

    with pytest.raises(ValueError, match="blank"):
        list(
            stream(
                contract_source.source_name,
                language="   ",
                source_kwargs=contract_source.source_kwargs,
            )
        )


@pytest.mark.parametrize("paged", [False, True])
def test_contract_search_native_and_regex_fallback(
    contract_source: ContractHarness,
    paged: bool,
) -> None:
    """search filters natively or via case-insensitive re.search over body/pages."""
    matched = list(
        stream(
            contract_source.source_name,
            paged=paged,
            search=contract_source.search_term.upper(),
            source_kwargs=contract_source.source_kwargs,
        )
    )
    assert [doc.id for doc in matched] == contract_source.expected_search_ids
    if paged:
        assert matched[0].body is None
        assert matched[0].pages is not None
    else:
        assert matched[0].body is not None
        assert matched[0].pages is None

    limited = list(
        stream(
            contract_source.source_name,
            paged=paged,
            search=contract_source.search_term,
            limit=1,
            source_kwargs=contract_source.source_kwargs,
        )
    )
    assert [doc.id for doc in limited] == contract_source.expected_search_ids[:1]


@pytest.mark.parametrize("paged", [False, True])
def test_contract_search_client_side_regex_over_body_and_pages(paged: bool) -> None:
    """Sources without native search filter case-insensitively over body and pages."""

    def arxiv_handler(http_request: httpx.Request) -> httpx.Response:
        assert "search_query" not in http_request.url.params
        start = int(http_request.url.params.get("start", "0"))
        max_results = int(http_request.url.params.get("max_results", "10"))
        page_entries = _ARXIV_FIXTURE_ENTRIES[start : start + max_results]
        return httpx.Response(
            200,
            text=_render_arxiv_feed(
                page_entries,
                total_results=len(_ARXIV_FIXTURE_ENTRIES),
                start_index=start,
            ),
        )

    # arXiv id_list-only lookup falls back to client-side re.search over body/pages.
    arxiv_matches = list(
        stream(
            "arxiv",
            id_list=["2401.00001v1", "2401.00002v1", "2401.00003v1"],
            paged=paged,
            search=r"second\s+abstract",
            source_kwargs={
                "transport": httpx.MockTransport(arxiv_handler),
                "min_request_interval": 0.0,
                "page_size": 2,
            },
        )
    )
    assert [doc.id for doc in arxiv_matches] == ["arxiv:2401.00001v1"]

    # Custom DataSource without native search applies filter_documents_by_search over body/pages.
    custom_registry = SourceRegistry()

    @custom_registry.register_source("notes")
    class NotesSource(DataSource):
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
            self.validate_limit(limit)
            self.normalize_language(language)
            if self.parse_since(since) is not None:
                return self.empty_stream()
            records = [
                ("notes:1", "Intro", ["Intro page.", "Background section."]),
                ("notes:2", "Thalamus", ["Overview page.", "THALAMUS Memory circuits."]),
                ("notes:3", "Empty", None),
            ]
            docs = (
                Document(
                    id=doc_id,
                    title=title,
                    **format_text(pages=raw_pages, paged=paged).as_dict(),
                )
                for doc_id, title, raw_pages in records
            )
            return filter_documents_by_search(docs, search, limit=limit)

    note_matches = list(
        stream(
            "notes",
            paged=paged,
            search=r"thalamus\s+memory",
            limit=1,
            registry=custom_registry,
        )
    )
    assert [doc.id for doc in note_matches] == ["notes:2"]
    if paged:
        assert note_matches[0].body is None
        assert note_matches[0].pages == ["Overview page.", "THALAMUS Memory circuits."]
    else:
        assert note_matches[0].body == "Overview page.\n\nTHALAMUS Memory circuits."
        assert note_matches[0].pages is None

    # Unsupported language is ignored (returns all) on custom sources too.
    assert [d.id for d in stream("notes", language="de", registry=custom_registry)] == [
        "notes:1",
        "notes:2",
        "notes:3",
    ]


@pytest.mark.parametrize("paged", [False, True])
def test_contract_include_authors_population(
    contract_source: ContractHarness,
    paged: bool,
) -> None:
    """include_authors=False leaves authors=[], True populates available or []."""
    without_authors = list(
        stream(
            contract_source.source_name,
            paged=paged,
            include_authors=False,
            source_kwargs=contract_source.source_kwargs,
        )
    )
    assert all(doc.authors == [] for doc in without_authors)

    with_authors = list(
        stream(
            contract_source.source_name,
            paged=paged,
            include_authors=True,
            source_kwargs=contract_source.source_kwargs,
        )
    )
    assert with_authors[0].authors == ["Alice Researcher", "Bob Scientist"]
    assert with_authors[1].authors == ["Carol Theorist"]
    assert with_authors[2].authors == []


def test_contract_lazy_early_stop_and_zero_disk_writes(
    contract_source: ContractHarness,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stopping early avoids fetching extra pages and writes zero files to disk."""
    monkeypatch.chdir(tmp_path)
    contract_source.reset_fetch_count()

    doc_iter = stream(
        contract_source.source_name,
        paged=True,
        source_kwargs=contract_source.source_kwargs,
    )
    assert contract_source.get_fetch_count() == 0
    assert list(tmp_path.iterdir()) == []

    first_doc = next(doc_iter)
    assert first_doc.id == contract_source.expected_ids[0]
    assert contract_source.get_fetch_count() == 1

    close_fn = getattr(doc_iter, "close", None)
    if callable(close_fn):
        close_fn()

    assert contract_source.get_fetch_count() == 1
    assert list(tmp_path.iterdir()) == []
