"""Cross-source contract tests for korpus top-level streaming and registry APIs."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import httpx
import pytest

import korpus
from korpus import (
    DataSource,
    Document,
    ScientificPaperDocument,
    SourceRegistry,
    UnknownSourceError,
    default_registry,
    format_text,
    get_source,
    list_sources,
    register_source,
    stream,
)

_ARXIV_PAGE_1 = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <opensearch:totalResults>3</opensearch:totalResults>
  <opensearch:startIndex>0</opensearch:startIndex>
  <opensearch:itemsPerPage>2</opensearch:itemsPerPage>
  <entry>
    <id>http://arxiv.org/abs/2401.00001v1</id>
    <published>2024-01-10T09:00:00Z</published>
    <title>Attention Routing in Large Corpora</title>
    <summary>First abstract paragraph.

Second abstract paragraph.</summary>
    <arxiv:doi>10.48550/arXiv.2401.00001</arxiv:doi>
    <link href="http://arxiv.org/abs/2401.00001v1" rel="alternate" type="text/html"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2401.00002v1</id>
    <published>2024-01-11T09:00:00Z</published>
    <title>Unified Streaming Interfaces</title>
    <summary>Single paragraph summary.</summary>
    <link href="http://arxiv.org/abs/2401.00002v1" rel="alternate" type="text/html"/>
  </entry>
</feed>
"""

_ARXIV_PAGE_2 = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <opensearch:totalResults>3</opensearch:totalResults>
  <opensearch:startIndex>2</opensearch:startIndex>
  <opensearch:itemsPerPage>1</opensearch:itemsPerPage>
  <entry>
    <id>http://arxiv.org/abs/2401.00003v1</id>
    <published>2024-01-12T09:00:00Z</published>
    <title>Metadata Only Paper</title>
    <summary>   </summary>
    <link href="http://arxiv.org/abs/2401.00003v1" rel="alternate" type="text/html"/>
  </entry>
</feed>
"""

_ARXIV_EMPTY = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <opensearch:totalResults>0</opensearch:totalResults>
  <opensearch:startIndex>0</opensearch:startIndex>
  <opensearch:itemsPerPage>0</opensearch:itemsPerPage>
</feed>
"""

_ARXIV_QUERY_MATCH = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <opensearch:totalResults>1</opensearch:totalResults>
  <opensearch:startIndex>0</opensearch:startIndex>
  <opensearch:itemsPerPage>1</opensearch:itemsPerPage>
  <entry>
    <id>http://arxiv.org/abs/2401.00001v1</id>
    <published>2024-01-10T09:00:00Z</published>
    <title>Attention Routing in Large Corpora</title>
    <summary>First abstract paragraph.

Second abstract paragraph.</summary>
    <arxiv:doi>10.48550/arXiv.2401.00001</arxiv:doi>
    <link href="http://arxiv.org/abs/2401.00001v1" rel="alternate" type="text/html"/>
  </entry>
</feed>
"""

_OPENALEX_PAGE_1: dict[str, Any] = {
    "meta": {"count": 3, "next_cursor": "cursor-2"},
    "results": [
        {
            "id": "https://openalex.org/W1001",
            "doi": "https://doi.org/10.1000/oa.1001",
            "title": "Attention Routing in Large Corpora",
            "publication_date": "2024-01-10",
            "abstract_inverted_index": {"First": [0], "abstract.": [1]},
        },
        {
            "id": "https://openalex.org/W1002",
            "title": "Unified Streaming Interfaces",
            "publication_date": "2024-01-11",
            "abstract_inverted_index": {"Second": [0], "abstract.": [1]},
        },
    ],
}

_OPENALEX_PAGE_2: dict[str, Any] = {
    "meta": {"count": 3, "next_cursor": None},
    "results": [
        {
            "id": "https://openalex.org/W1003",
            "title": "Metadata Only Work",
            "publication_date": "2024-01-12",
            "abstract_inverted_index": None,
        }
    ],
}

_OPENALEX_EMPTY: dict[str, Any] = {
    "meta": {"count": 0, "next_cursor": None},
    "results": [],
}

_OPENALEX_QUERY_MATCH: dict[str, Any] = {
    "meta": {"count": 1, "next_cursor": None},
    "results": [_OPENALEX_PAGE_1["results"][0]],
}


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
                "pages": ["Lead paragraph.", "Second paragraph."],
                "url": "https://news.example.org/news-1",
            },
            {
                "id": "news:news-2",
                "source_id": "news-2",
                "title": "Unified Streaming Interfaces",
                "date": dt.date(2024, 1, 11),
                "pages": ["Single news summary."],
                "url": "https://news.example.org/news-2",
            },
            {
                "id": "news:news-3",
                "source_id": "news-3",
                "title": "Metadata Only Bulletin",
                "date": dt.date(2024, 1, 12),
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
        limit: int | None = None,
        **kwargs: Any,
    ) -> Iterator[NewsDocument]:
        self.validate_limit(limit)
        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise TypeError(
                f"Unexpected keyword argument(s) for MockNewsSource.stream(): {unknown}"
            )

        if query is not None and not query.strip():
            raise ValueError("query must not be blank when provided.")

        def _iterate() -> Iterator[NewsDocument]:
            if limit == 0:
                return
            matching = [
                record
                for record in self._records
                if query is None or query.lower() in record["title"].lower()
            ]
            yielded = 0
            for start in range(0, len(matching), self.page_size):
                self.fetch_calls += 1
                batch = matching[start : start + self.page_size]
                for record in batch:
                    text = format_text(pages=record["pages"], paged=paged)
                    yield NewsDocument(
                        id=record["id"],
                        source_id=record["source_id"],
                        title=record["title"],
                        date=record["date"],
                        url=record["url"],
                        outlet=self.outlet,
                        extra={"outlet": self.outlet},
                        **text.as_dict(),
                    )
                    yielded += 1
                    if limit is not None and yielded >= limit:
                        return

        return _iterate()


@dataclass
class ContractHarness:
    """Per-source fixture state used by cross-source contract tests."""

    source_name: str
    expected_doc_type: type[Document]
    expected_ids: list[str]
    query_match: str
    expected_match_ids: list[str]
    source_kwargs: dict[str, Any]
    get_fetch_count: Callable[[], int]
    reset_fetch_count: Callable[[], None]


@pytest.fixture(params=["arxiv", "openalex", "news"])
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
            start = int(http_request.url.params.get("start", "0"))
            if "nonexistent" in search_query:
                body = _ARXIV_EMPTY
            elif "attention" in search_query.lower():
                body = _ARXIV_QUERY_MATCH if start == 0 else _ARXIV_EMPTY
            elif start == 0:
                body = _ARXIV_PAGE_1
            else:
                body = _ARXIV_PAGE_2
            return httpx.Response(200, text=body)

        yield ContractHarness(
            source_name="arxiv",
            expected_doc_type=ScientificPaperDocument,
            expected_ids=[
                "arxiv:2401.00001v1",
                "arxiv:2401.00002v1",
                "arxiv:2401.00003v1",
            ],
            query_match="attention",
            expected_match_ids=["arxiv:2401.00001v1"],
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
            cursor = http_request.url.params.get("cursor", "*")
            if "nonexistent" in search_query:
                payload = _OPENALEX_EMPTY
            elif "attention" in search_query.lower():
                payload = _OPENALEX_QUERY_MATCH if cursor == "*" else _OPENALEX_EMPTY
            elif cursor == "*":
                payload = _OPENALEX_PAGE_1
            else:
                payload = _OPENALEX_PAGE_2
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
            source_kwargs={
                "transport": httpx.MockTransport(openalex_handler),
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
            source_kwargs={"outlet": "Contract Gazette", "page_size": 2},
            get_fetch_count=lambda: sum(src.fetch_calls for src in created_sources),
            reset_fetch_count=reset_news_count,
        )
    finally:
        if "news" in default_registry:
            default_registry.unregister_source("news")


def test_top_level_public_api_exports() -> None:
    """Verify required public symbols are exported at top-level korpus."""
    expected_symbols = {
        "DataSource",
        "Document",
        "ScientificPaperDocument",
        "get_source",
        "list_sources",
        "register_source",
        "stream",
    }
    assert expected_symbols.issubset(set(korpus.__all__))
    assert {"arxiv", "openalex"}.issubset(set(list_sources()))
    assert korpus.Document is Document
    assert korpus.ScientificPaperDocument is ScientificPaperDocument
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
