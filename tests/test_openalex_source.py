"""Unit tests for the OpenAlex data source connector."""

from __future__ import annotations

import datetime as dt
import importlib
import inspect
from typing import Any

import httpx
import pytest

import korpus
from korpus import (
    DataSource,
    KorpusError,
    OpenAlexSource,
    RateLimiter,
    ScientificPaperDocument,
    SourceFetchError,
    SourceNotFoundError,
    get_source,
    list_sources,
)
from korpus.sources.openalex import (
    DEFAULT_MIN_REQUEST_INTERVAL,
    MAX_PAGE_SIZE,
    OPENALEX_WORKS_URL,
    reconstruct_abstract,
)
from korpus.sources.openalex import (
    OpenAlexSource as ModuleOpenAlexSource,
)

WORKS_PAGE_1: dict[str, Any] = {
    "meta": {
        "count": 5,
        "db_response_time_ms": 18,
        "page": None,
        "per_page": 2,
        "next_cursor": "cursor-page-2",
    },
    "results": [
        {
            "id": "https://openalex.org/W2741809807",
            "doi": "https://doi.org/10.1038/s41586-020-2649-2",
            "title": "  Attention   Mechanisms in\nOpenAlex Corpora  ",
            "display_name": "Fallback Display Name",
            "publication_date": "2024-03-15",
            "publication_year": 2024,
            "type": "article",
            "language": "en",
            "cited_by_count": 42,
            "primary_location": {
                "landing_page_url": "https://journal.example.org/articles/attention",
                "pdf_url": "https://journal.example.org/articles/attention.pdf",
                "source": {"display_name": "Journal of Corpus Research"},
            },
            "best_oa_location": {
                "landing_page_url": "https://oa.example.org/attention",
                "pdf_url": "https://oa.example.org/attention.pdf",
            },
            "open_access": {
                "is_oa": True,
                "oa_status": "gold",
                "oa_url": "https://oa.example.org/attention.pdf",
            },
            "authorships": [
                {"author": {"display_name": "Alice Researcher"}},
                {"author": {"display_name": "Bob Scientist"}},
            ],
            "primary_topic": {"display_name": "Natural Language Processing"},
            "abstract_inverted_index": {
                "quality": [5],
                "OpenAlex": [3],
                "We": [0],
                "in": [2, 6],
                "study": [1],
                "corpora.": [7],
                "data": [4],
            },
        },
        {
            "id": "https://openalex.org/W1000000002",
            "doi": "http://dx.doi.org/10.1234/oa.only",
            "title": None,
            "display_name": "Display Name Fallback Title",
            "publication_date": "2023-11-01",
            "primary_location": None,
            "best_oa_location": None,
            "open_access": {
                "is_oa": True,
                "oa_status": "green",
                "oa_url": "https://repo.example.org/W1000000002",
            },
            "authorships": [{"raw_author_name": "Carol Theorist"}],
            "abstract_inverted_index": {
                "Only": [0],
                "OA": [1],
                "URL": [2],
                "present.": [3],
            },
        },
    ],
}

WORKS_PAGE_2: dict[str, Any] = {
    "meta": {
        "count": 5,
        "db_response_time_ms": 14,
        "page": None,
        "per_page": 2,
        "next_cursor": "cursor-page-3",
    },
    "results": [
        {
            "id": "https://openalex.org/W1000000003",
            "ids": {
                "openalex": "https://openalex.org/W1000000003",
                "doi": "doi:10.5555/ids.fallback",
            },
            "title": "OpenAlex URL Fallback Paper",
            "publication_date": "2022-05-20",
            "primary_location": {},
            "open_access": {"is_oa": False, "oa_status": "closed", "oa_url": None},
            "abstract_inverted_index": {"Short": [0], "summary.": [1]},
        },
        {
            "id": "W1000000004",
            "doi": None,
            "title": "Paper With Missing Fields",
            "publication_date": None,
            "abstract_inverted_index": None,
        },
    ],
}

WORKS_PAGE_3: dict[str, Any] = {
    "meta": {
        "count": 5,
        "db_response_time_ms": 11,
        "page": None,
        "per_page": 1,
        "next_cursor": None,
    },
    "results": [
        {
            "id": "https://openalex.org/W1000000005",
            "doi": "10.9999/final.paper",
            "title": "Final Fifth Work",
            "publication_date": "2024-06-01T09:30:00Z",
            "best_oa_location": {
                "landing_page_url": "https://oa.example.org/W1000000005",
            },
            "abstract_inverted_index": {"Fifth": [0], "work": [1], "abstract.": [2]},
        }
    ],
}

WORKS_EMPTY: dict[str, Any] = {
    "meta": {
        "count": 0,
        "db_response_time_ms": 5,
        "page": None,
        "per_page": 100,
        "next_cursor": None,
    },
    "results": [],
}


def _build_paginated_transport(
    requests_log: list[httpx.Request] | None = None,
    *,
    cursor_pages: dict[str, dict[str, Any]] | None = None,
    pdf_payloads: dict[str, bytes | int] | None = None,
) -> httpx.MockTransport:
    pages = (
        cursor_pages
        if cursor_pages is not None
        else {
            "*": WORKS_PAGE_1,
            "cursor-page-2": WORKS_PAGE_2,
            "cursor-page-3": WORKS_PAGE_3,
        }
    )
    pdfs = pdf_payloads or {}

    def handler(request: httpx.Request) -> httpx.Response:
        if requests_log is not None:
            requests_log.append(request)

        url_str = str(request.url)
        if url_str in pdfs:
            payload = pdfs[url_str]
            if isinstance(payload, int):
                return httpx.Response(payload)
            return httpx.Response(200, content=payload)

        if request.url.path == "/works":
            cursor = request.url.params.get("cursor", "*")
            per_page = int(request.url.params.get("per-page", "100"))
            body = pages.get(cursor, WORKS_EMPTY)
            if cursor == "cursor-page-2" and per_page == 1 and "results" in body:
                trimmed = {
                    **body,
                    "results": body["results"][:1],
                }
                return httpx.Response(200, json=trimmed)
            return httpx.Response(200, json=body)

        return httpx.Response(404)

    return httpx.MockTransport(handler)


def test_openalex_source_is_registered_and_exported() -> None:
    """get_source('openalex') resolves to a registered OpenAlexSource instance."""
    assert OpenAlexSource is ModuleOpenAlexSource
    assert korpus.OpenAlexSource is OpenAlexSource
    assert "openalex" in list_sources()

    source = get_source("openalex", mailto="research@example.org", api_key="secret-key")
    assert isinstance(source, OpenAlexSource)
    assert isinstance(source, DataSource)
    assert source.name == "openalex"
    assert source.base_url == OPENALEX_WORKS_URL
    assert source.mailto == "research@example.org"
    assert source.api_key == "secret-key"
    source.close()


def test_reconstruct_abstract_handles_ordering_duplicates_gaps_and_empty() -> None:
    """reconstruct_abstract handles out-of-order keys, repeated words, gaps, and empty inputs."""
    assert reconstruct_abstract(None) is None
    assert reconstruct_abstract({}) is None
    assert reconstruct_abstract({"": [0], "   ": [1]}) is None
    assert reconstruct_abstract({"ignored": []}) is None

    inverted = {
        "world": [1, 4],
        "hello": [0, 3],
        "gap": [10],
        "  spaced\n": [2],
        "bad_neg": [-1],
    }
    assert reconstruct_abstract(inverted) == "hello world spaced hello world gap"


def test_openalex_field_mapping_metadata_and_paged_false_vs_true() -> None:
    """OpenAlex JSON fields map to ScientificPaperDocument with mutually exclusive text."""
    transport = _build_paginated_transport()

    with OpenAlexSource(transport=transport, min_request_interval=0.0, page_size=2) as source:
        unpaged = list(source.stream("openalex corpora", paged=False))
        paged = list(source.stream("openalex corpora", paged=True))

    assert len(unpaged) == 5
    assert len(paged) == 5
    assert all(isinstance(doc, ScientificPaperDocument) for doc in unpaged)

    first = unpaged[0]
    assert first.id == "openalex:W2741809807"
    assert first.source_id == "W2741809807"
    assert first.title == "Attention Mechanisms in OpenAlex Corpora"
    assert first.date == dt.date(2024, 3, 15)
    assert first.url == "https://journal.example.org/articles/attention"
    assert first.doi == "10.1038/s41586-020-2649-2"
    assert first.body == "We study in OpenAlex data quality in corpora."
    assert first.pages is None
    assert first.authors == []
    assert first.extra == {
        "authors": ["Alice Researcher", "Bob Scientist"],
        "publication_year": 2024,
        "type": "article",
        "language": "en",
        "cited_by_count": 42,
        "is_oa": True,
        "oa_status": "gold",
        "oa_url": "https://oa.example.org/attention.pdf",
        "pdf_url": "https://oa.example.org/attention.pdf",
        "venue": "Journal of Corpus Research",
        "openalex_url": "https://openalex.org/W2741809807",
        "primary_topic": "Natural Language Processing",
    }

    first_paged = paged[0]
    assert first_paged.body is None
    assert first_paged.pages == ["We study in OpenAlex data quality in corpora."]

    # Work 2: display_name title fallback, dx.doi.org normalization, oa_url fallback.
    second = unpaged[1]
    assert second.id == "openalex:W1000000002"
    assert second.source_id == "W1000000002"
    assert second.title == "Display Name Fallback Title"
    assert second.doi == "10.1234/oa.only"
    assert second.url == "https://repo.example.org/W1000000002"
    assert second.extra["authors"] == ["Carol Theorist"]

    # Work 3: ids.doi fallback, OpenAlex URL fallback when no landing/OA URL is present.
    third = unpaged[2]
    assert third.doi == "10.5555/ids.fallback"
    assert third.url == "https://openalex.org/W1000000003"
    assert third.body == "Short summary."

    # Work 4: missing DOI, date, URL, and abstract_inverted_index.
    fourth = unpaged[3]
    assert fourth.id == "openalex:W1000000004"
    assert fourth.source_id == "W1000000004"
    assert fourth.date is None
    assert fourth.url is None
    assert fourth.doi is None
    assert fourth.body is None
    assert fourth.pages is None
    assert paged[3].body is None
    assert paged[3].pages is None

    # Work 5: best_oa_location landing_page_url fallback, bare DOI, ISO datetime date.
    fifth = unpaged[4]
    assert fifth.doi == "10.9999/final.paper"
    assert fifth.url == "https://oa.example.org/W1000000005"
    assert fifth.date == dt.datetime(2024, 6, 1, 9, 30, tzinfo=dt.UTC)


def test_openalex_cursor_pagination_is_lazy_and_stops_at_limit() -> None:
    """Cursor pagination fetches lazily via cursor=*/next_cursor and stops at limit."""
    requests_log: list[httpx.Request] = []
    transport = _build_paginated_transport(requests_log)

    with OpenAlexSource(transport=transport, min_request_interval=0.0, page_size=2) as source:
        # limit=0 performs zero HTTP calls.
        assert list(source.stream("ml", limit=0)) == []
        assert len(requests_log) == 0

        # Pulling 1st item fetches only cursor=*.
        stream_iter = source.stream("ml", limit=3)
        first_doc = next(stream_iter)
        assert first_doc.source_id == "W2741809807"
        assert len(requests_log) == 1
        assert requests_log[0].url.params["cursor"] == "*"
        assert requests_log[0].url.params["per-page"] == "2"

        # 2nd item comes from the already-fetched first page.
        second_doc = next(stream_iter)
        assert second_doc.source_id == "W1000000002"
        assert len(requests_log) == 1

        # 3rd item triggers cursor=cursor-page-2 with per-page capped to remaining limit (1).
        third_doc = next(stream_iter)
        assert third_doc.source_id == "W1000000003"
        assert len(requests_log) == 2
        assert requests_log[1].url.params["cursor"] == "cursor-page-2"
        assert requests_log[1].url.params["per-page"] == "1"

        with pytest.raises(StopIteration):
            next(stream_iter)
        assert len(requests_log) == 2

    # Full stream across all pages stops cleanly when next_cursor is None.
    requests_log.clear()
    with OpenAlexSource(transport=transport, min_request_interval=0.0, page_size=2) as source:
        all_docs = list(source.stream("ml"))
    assert [doc.source_id for doc in all_docs] == [
        "W2741809807",
        "W1000000002",
        "W1000000003",
        "W1000000004",
        "W1000000005",
    ]
    assert [
        (r.url.params["cursor"], r.url.params["per-page"]) for r in requests_log
    ] == [
        ("*", "2"),
        ("cursor-page-2", "2"),
        ("cursor-page-3", "2"),
    ]


def test_openalex_query_polite_pool_api_key_filter_sort_and_select_params() -> None:
    """Query, mailto, api_key, filter, sort, select, and cursor map to OpenAlex query params."""
    requests_log: list[httpx.Request] = []
    transport = _build_paginated_transport(requests_log, cursor_pages={"*": WORKS_EMPTY})

    with OpenAlexSource(
        transport=transport,
        min_request_interval=0.0,
        mailto="pool@example.org",
        api_key="oa-key-123",
        filter="is_oa:true",
        sort="cited_by_count:desc",
        select=["id", "title", "doi"],
    ) as source:
        list(source.stream())
        list(
            source.stream(
                "foundation models",
                mailto="override@example.org",
                api_key="override-key",
                filter="publication_year:2024",
                sort="publication_date:desc",
                select="id,display_name",
                cursor="custom-cursor",
            )
        )

    req0_params = requests_log[0].url.params
    assert "search" not in req0_params
    assert req0_params["cursor"] == "*"
    assert req0_params["mailto"] == "pool@example.org"
    assert req0_params["api_key"] == "oa-key-123"
    assert req0_params["filter"] == "is_oa:true"
    assert req0_params["sort"] == "cited_by_count:desc"
    assert req0_params["select"] == "id,title,doi"

    req1_params = requests_log[1].url.params
    assert req1_params["search"] == "foundation models"
    assert req1_params["cursor"] == "custom-cursor"
    assert req1_params["mailto"] == "override@example.org"
    assert req1_params["api_key"] == "override-key"
    assert req1_params["filter"] == "publication_year:2024"
    assert req1_params["sort"] == "publication_date:desc"
    assert req1_params["select"] == "id,display_name"


def test_openalex_text_paging_and_optional_fulltext_or_pdf() -> None:
    """Supports chunked abstract pages, inline fulltext, and PDF extraction with fallback."""
    fulltext_page: dict[str, Any] = {
        "meta": {"count": 1, "next_cursor": None},
        "results": [
            {
                "id": "https://openalex.org/W9001",
                "title": "Inline Fulltext Work",
                "publication_date": "2024-04-01",
                "abstract_inverted_index": {"Abstract": [0], "text.": [1]},
                "fulltext": "Section 1 intro.\fSection 2 methods.",
            }
        ],
    }

    transport = _build_paginated_transport(
        cursor_pages={"*": WORKS_PAGE_1},
        pdf_payloads={
            "https://oa.example.org/attention.pdf": b"fake-oa-pdf",
        },
    )
    fulltext_transport = _build_paginated_transport(cursor_pages={"*": fulltext_page})

    # Chunked abstract pages when paged=True and text_page_size is set.
    with OpenAlexSource(
        transport=transport,
        min_request_interval=0.0,
        text_page_size=20,
    ) as chunked_source:
        chunked = list(chunked_source.stream("attention", paged=True, limit=1))
    assert chunked[0].body is None
    assert chunked[0].pages is not None
    assert len(chunked[0].pages) >= 2
    assert all(len(page) <= 20 for page in chunked[0].pages)

    # Inline fulltext mode respects paged=False and paged=True and preserves abstract in extra.
    with OpenAlexSource(
        transport=fulltext_transport,
        min_request_interval=0.0,
        text_mode="fulltext",
    ) as ft_source:
        ft_unpaged = list(ft_source.stream(paged=False))
        ft_paged = list(ft_source.stream(paged=True))
    assert ft_unpaged[0].body == "Section 1 intro.\fSection 2 methods."
    assert ft_unpaged[0].pages is None
    assert ft_unpaged[0].extra["abstract"] == "Abstract text."
    assert ft_paged[0].body is None
    assert ft_paged[0].pages == ["Section 1 intro.", "Section 2 methods."]

    # PDF mode downloads pdf_url and falls back to abstract when PDF is missing/404.
    def fake_pdf_extractor(data: bytes) -> list[str]:
        assert data == b"fake-oa-pdf"
        return ["PDF Page One.", "PDF Page Two."]

    pdf_404_transport = _build_paginated_transport(
        cursor_pages={"*": WORKS_PAGE_1},
        pdf_payloads={"https://oa.example.org/attention.pdf": 404},
    )

    with OpenAlexSource(
        transport=transport,
        min_request_interval=0.0,
        text_mode="pdf",
        pdf_extractor=fake_pdf_extractor,
        fallback_to_abstract=True,
    ) as pdf_source:
        pdf_paged = list(pdf_source.stream(paged=True, limit=2))
        pdf_unpaged = list(pdf_source.stream(paged=False, limit=1))

    assert pdf_paged[0].body is None
    assert pdf_paged[0].pages == ["PDF Page One.", "PDF Page Two."]
    assert pdf_paged[0].extra["abstract"] == "We study in OpenAlex data quality in corpora."
    # Second work had no pdf_url -> fell back to reconstructed abstract.
    assert pdf_paged[1].body is None
    assert pdf_paged[1].pages == ["Only OA URL present."]
    assert pdf_unpaged[0].pages is None
    assert pdf_unpaged[0].body == "PDF Page One.\n\nPDF Page Two."

    # Disabling fallback surfaces SourceNotFoundError on 404 PDF.
    with (
        OpenAlexSource(
            transport=pdf_404_transport,
            min_request_interval=0.0,
            text_mode="pdf",
            pdf_extractor=fake_pdf_extractor,
            fallback_to_abstract=False,
        ) as strict_pdf_source,
        pytest.raises(SourceNotFoundError),
    ):
        list(strict_pdf_source.stream(limit=1))


def test_openalex_rate_limiting_defaults_and_deterministic_pacing() -> None:
    """Default rate limit respects OpenAlex spacing and paces consecutive cursor pages."""
    default_source = OpenAlexSource()
    try:
        assert default_source._client._rate_limiter is not None
        assert default_source._client._rate_limiter.min_interval == pytest.approx(
            DEFAULT_MIN_REQUEST_INTERVAL
        )
    finally:
        default_source.close()

    now = 10.0
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    limiter = RateLimiter(min_interval=0.1, clock=fake_clock, sleep=fake_sleep)
    transport = _build_paginated_transport()

    with OpenAlexSource(
        transport=transport,
        rate_limiter=limiter,
        page_size=2,
        sleep=fake_sleep,
    ) as source:
        docs = list(source.stream("ml"))

    assert len(docs) == 5
    # 3 API requests -> 2 inter-request sleeps of 0.1s each.
    assert sleeps == [pytest.approx(0.1), pytest.approx(0.1)]


def test_openalex_error_handling_and_parameter_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Malformed responses, API errors, missing PDF backend, and invalid args fail clearly."""
    api_err_transport = _build_paginated_transport(
        cursor_pages={"*": {"error": "Invalid query parameter", "message": "Bad filter syntax"}}
    )
    with (
        OpenAlexSource(transport=api_err_transport, min_request_interval=0.0) as source,
        pytest.raises(SourceFetchError, match="Bad filter syntax"),
    ):
        list(source.stream())

    bad_results_transport = _build_paginated_transport(
        cursor_pages={"*": {"meta": {}, "results": "not-a-list"}}
    )
    with (
        OpenAlexSource(transport=bad_results_transport, min_request_interval=0.0) as source,
        pytest.raises(SourceFetchError, match="missing 'results'"),
    ):
        list(source.stream())

    missing_id_transport = _build_paginated_transport(
        cursor_pages={"*": {"meta": {}, "results": [{"title": "No ID"}]}}
    )
    with (
        OpenAlexSource(transport=missing_id_transport, min_request_interval=0.0) as source,
        pytest.raises(SourceFetchError, match="missing required 'id'"),
    ):
        list(source.stream())

    # Missing pypdf with text_mode="pdf" and no pdf_extractor raises KorpusError before PDF fetch.
    requests_log: list[httpx.Request] = []
    pdf_transport = _build_paginated_transport(requests_log, cursor_pages={"*": WORKS_PAGE_1})
    original_import_module = importlib.import_module

    def missing_pypdf(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pypdf":
            raise ImportError("No module named 'pypdf'")
        return original_import_module(name, *args, **kwargs)

    monkeypatch.setattr("korpus.sources.openalex.importlib.import_module", missing_pypdf)
    with (
        OpenAlexSource(
            transport=pdf_transport,
            min_request_interval=0.0,
            text_mode="pdf",
            fallback_to_abstract=True,
        ) as source,
        pytest.raises(KorpusError, match="pdf_extractor"),
    ):
        list(source.stream(limit=1))
    assert len(requests_log) == 1

    # Parameter validation
    with pytest.raises(ValueError, match="page_size"):
        OpenAlexSource(page_size=0)
    with pytest.raises(ValueError, match="page_size"):
        OpenAlexSource(page_size=MAX_PAGE_SIZE + 1)
    with pytest.raises(ValueError, match="text_page_size"):
        OpenAlexSource(text_page_size=0)
    with pytest.raises(ValueError, match="mailto"):
        OpenAlexSource(mailto="   ")
    with pytest.raises(ValueError, match="api_key"):
        OpenAlexSource(api_key="   ")
    with pytest.raises(ValueError, match="filter"):
        OpenAlexSource(filter="   ")
    with pytest.raises(ValueError, match="sort"):
        OpenAlexSource(sort="   ")
    with pytest.raises(ValueError, match="select"):
        OpenAlexSource(select=[])
    with pytest.raises(ValueError, match="text_mode"):
        OpenAlexSource(text_mode="html")  # type: ignore[arg-type]

    with OpenAlexSource(transport=pdf_transport, min_request_interval=0.0) as source:
        with pytest.raises(ValueError, match="non-negative"):
            source.stream(limit=-1)
        with pytest.raises(ValueError, match="blank"):
            source.stream("   ")
        with pytest.raises(TypeError, match="query must be"):
            source.stream(123)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="blank"):
            source.stream(search="   ")
        with pytest.raises(TypeError, match="search must be"):
            source.stream(search=123)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="at most one of 'query' or 'search'"):
            source.stream("attention", search="thalamus memory")
        with pytest.raises(ValueError, match="YYYY-MM-DD"):
            source.stream(since="2024/01/01")
        with pytest.raises(ValueError, match="blank"):
            source.stream(since="   ")
        with pytest.raises(ValueError, match="Invalid since date"):
            source.stream(since="2023-02-29")
        with pytest.raises(TypeError, match="since must be"):
            source.stream(since=20240101)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="blank"):
            source.stream(language="   ")
        with pytest.raises(TypeError, match="language must be"):
            source.stream(language=123)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="cursor"):
            source.stream(cursor="   ")
        with pytest.raises(TypeError, match="Unexpected keyword"):
            source.stream(unknown_option=True)


def test_openalex_unified_since_language_search_and_combined_filters() -> None:
    """since, language, and search map cleanly to OpenAlex query and filter parameters."""
    params = inspect.signature(OpenAlexSource.stream).parameters
    assert "since" in params and params["since"].default is None
    assert "language" in params and params["language"].default is None
    assert "limit" in params and params["limit"].default is None
    assert "search" in params and params["search"].default is None
    assert "include_authors" in params and params["include_authors"].default is False

    requests_log: list[httpx.Request] = []
    transport = _build_paginated_transport(requests_log, cursor_pages={"*": WORKS_EMPTY})

    with OpenAlexSource(
        transport=transport,
        min_request_interval=0.0,
        filter="is_oa:true",
    ) as source:
        # 1. since as ISO string appends from_publication_date to constructor filter.
        list(source.stream(since="2024-03-15"))
        # 2. since as datetime.date + language normalized + per-call filter override.
        list(
            source.stream(
                since=dt.date(2024, 1, 10),
                language=" EN ",
                filter="type:article,cited_by_count:>5",
                search="  thalamus memory  ",
            )
        )
        # 3. search alone without filter.
        list(source.stream(search="thalamus memory", filter=None))

    assert requests_log[0].url.params["filter"] == "is_oa:true,from_publication_date:2024-03-15"
    assert "search" not in requests_log[0].url.params

    assert (
        requests_log[1].url.params["filter"]
        == "type:article,cited_by_count:>5,from_publication_date:2024-01-10,language:en"
    )
    assert requests_log[1].url.params["search"] == "thalamus memory"

    # Overriding constructor filter with filter=None omits the filter param.
    assert "filter" not in requests_log[2].url.params
    assert requests_log[2].url.params["search"] == "thalamus memory"

    bare_log: list[httpx.Request] = []
    bare_transport = _build_paginated_transport(bare_log, cursor_pages={"*": WORKS_EMPTY})
    with OpenAlexSource(transport=bare_transport, min_request_interval=0.0) as bare_source:
        list(bare_source.stream(since=" 2024-05-01 "))
        list(bare_source.stream(language="fr"))
        list(bare_source.stream(search="thalamus memory", since="2024-01-01", language="de"))

    assert bare_log[0].url.params["filter"] == "from_publication_date:2024-05-01"
    assert bare_log[1].url.params["filter"] == "language:fr"
    assert bare_log[2].url.params["filter"] == "from_publication_date:2024-01-01,language:de"
    assert bare_log[2].url.params["search"] == "thalamus memory"


def test_openalex_include_authors_controls_document_authors_population() -> None:
    """include_authors=False leaves doc.authors=[], while True extracts from authorships."""
    page_with_edge_authors: dict[str, Any] = {
        "meta": {"count": 1, "next_cursor": None},
        "results": [
            {
                "id": "https://openalex.org/W9999",
                "title": "Empty Authorships Work",
                "authorships": [
                    "invalid-entry",
                    {"author": {"display_name": "   "}},
                    {"author": {}},
                ],
            }
        ],
    }

    transport = _build_paginated_transport()
    edge_transport = _build_paginated_transport(cursor_pages={"*": page_with_edge_authors})

    with OpenAlexSource(transport=transport, min_request_interval=0.0, page_size=2) as source:
        docs_default = list(source.stream())
        docs_without_authors = list(source.stream(include_authors=False))
        docs_with_authors = list(source.stream(include_authors=True))

    assert len(docs_default) == 5
    assert all(doc.authors == [] for doc in docs_default)
    assert all(doc.authors == [] for doc in docs_without_authors)

    assert docs_with_authors[0].authors == ["Alice Researcher", "Bob Scientist"]
    assert docs_with_authors[1].authors == ["Carol Theorist"]
    assert docs_with_authors[2].authors == []
    assert docs_with_authors[3].authors == []
    assert docs_with_authors[4].authors == []

    # Mutating doc.authors does not mutate doc.extra["authors"].
    docs_with_authors[0].authors.append("Mutated Author")
    assert docs_with_authors[0].extra["authors"] == ["Alice Researcher", "Bob Scientist"]

    with OpenAlexSource(transport=edge_transport, min_request_interval=0.0) as edge_source:
        edge_docs = list(edge_source.stream(include_authors=True))
    assert edge_docs[0].authors == []


def test_openalex_top_level_korpus_stream_forwards_all_unified_parameters() -> None:
    """korpus.stream('openalex', ...) forwards since, language, limit, search, include_authors."""
    requests_log: list[httpx.Request] = []
    transport = _build_paginated_transport(requests_log)

    docs = list(
        korpus.stream(
            "openalex",
            since="2024-01-01",
            language="en",
            limit=2,
            search="thalamus memory",
            include_authors=True,
            source_kwargs={"transport": transport, "min_request_interval": 0.0, "page_size": 5},
            filter="is_oa:true",
        )
    )

    assert len(docs) == 2
    assert docs[0].authors == ["Alice Researcher", "Bob Scientist"]
    assert docs[1].authors == ["Carol Theorist"]
    assert len(requests_log) == 1
    assert requests_log[0].url.params["search"] == "thalamus memory"
    assert (
        requests_log[0].url.params["filter"]
        == "is_oa:true,from_publication_date:2024-01-01,language:en"
    )
    assert requests_log[0].url.params["per-page"] == "2"
