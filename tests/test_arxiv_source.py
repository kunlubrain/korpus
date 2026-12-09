"""Unit tests for the arXiv data source connector."""

from __future__ import annotations

import datetime as dt
import inspect
from typing import Any

import httpx
import pytest

import korpus
from korpus import (
    ArxivSource,
    DataSource,
    KorpusError,
    RateLimiter,
    ScientificPaperDocument,
    SourceFetchError,
    SourceNotFoundError,
    get_source,
    list_sources,
)
from korpus.sources.arxiv import (
    ARXIV_API_URL,
    DEFAULT_MIN_REQUEST_INTERVAL,
)
from korpus.sources.arxiv import (
    ArxivSource as ModuleArxivSource,
)

FEED_PAGE_1 = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <title type="html">ArXiv Query: search_query=all:transformers</title>
  <id>http://arxiv.org/api/query</id>
  <updated>2024-01-15T00:00:00-05:00</updated>
  <opensearch:totalResults>5</opensearch:totalResults>
  <opensearch:startIndex>0</opensearch:startIndex>
  <opensearch:itemsPerPage>2</opensearch:itemsPerPage>
  <entry>
    <id>http://arxiv.org/abs/2401.00001v1</id>
    <updated>2024-01-03T12:00:00Z</updated>
    <published>2024-01-01T18:00:00Z</published>
    <title>Attention Is Still
      All You Need</title>
    <summary>  We propose a simple
      transformer architecture.

      Empirical evaluations show strong gains.  </summary>
    <author>
      <name>Alice Researcher</name>
      <arxiv:affiliation>Example Lab</arxiv:affiliation>
    </author>
    <author>
      <name>Bob Scientist</name>
    </author>
    <arxiv:doi>10.48550/arXiv.2401.00001</arxiv:doi>
    <link title="doi" href="https://doi.org/10.48550/arXiv.2401.00001" rel="related"/>
    <arxiv:comment>12 pages, 4 figures</arxiv:comment>
    <arxiv:journal_ref>NeurIPS 2024</arxiv:journal_ref>
    <link href="http://arxiv.org/abs/2401.00001v1" rel="alternate" type="text/html"/>
    <link title="pdf" href="http://arxiv.org/pdf/2401.00001v1"
          rel="related" type="application/pdf"/>
    <arxiv:primary_category term="cs.CL" scheme="http://arxiv.org/schemas/atom"/>
    <category term="cs.CL" scheme="http://arxiv.org/schemas/atom"/>
    <category term="cs.LG" scheme="http://arxiv.org/schemas/atom"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/hep-th/9901001v2</id>
    <updated>1999-02-01T10:30:00Z</updated>
    <title>Old-Style Identifier Without Published Date</title>
    <summary>Abstract for an older arXiv preprint without explicit DOI.</summary>
    <author><name>Carol Theorist</name></author>
    <link href="http://arxiv.org/abs/hep-th/9901001v2" rel="alternate" type="text/html"/>
    <link title="pdf" href="http://arxiv.org/pdf/hep-th/9901001v2"
          rel="related" type="application/pdf"/>
    <arxiv:primary_category term="hep-th" scheme="http://arxiv.org/schemas/atom"/>
    <category term="hep-th" scheme="http://arxiv.org/schemas/atom"/>
  </entry>
</feed>
"""

FEED_PAGE_2 = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <opensearch:totalResults>5</opensearch:totalResults>
  <opensearch:startIndex>2</opensearch:startIndex>
  <opensearch:itemsPerPage>2</opensearch:itemsPerPage>
  <entry>
    <id>http://arxiv.org/abs/2401.00003v1</id>
    <published>2024-01-05T08:15:00Z</published>
    <title>Paper Three With Link DOI Only</title>
    <summary>Paper three summary text.</summary>
    <link title="doi" href="http://dx.doi.org/10.1234/paper.three" rel="related"/>
    <link href="http://arxiv.org/abs/2401.00003v1" rel="alternate" type="text/html"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2401.00004v1</id>
    <published>2024-01-06T09:00:00Z</published>
    <title>Paper Four Without Summary</title>
    <summary>   </summary>
    <link href="http://arxiv.org/abs/2401.00004v1" rel="alternate" type="text/html"/>
  </entry>
</feed>
"""

FEED_PAGE_3 = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <opensearch:totalResults>5</opensearch:totalResults>
  <opensearch:startIndex>4</opensearch:startIndex>
  <opensearch:itemsPerPage>1</opensearch:itemsPerPage>
  <entry>
    <id>http://arxiv.org/abs/2401.00005v1</id>
    <published>2024-01-07T11:45:00Z</published>
    <title>Final Fifth Paper</title>
    <summary>Fifth paper summary.</summary>
    <link href="http://arxiv.org/abs/2401.00005v1" rel="alternate" type="text/html"/>
  </entry>
</feed>
"""

FEED_EMPTY = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">
  <opensearch:totalResults>0</opensearch:totalResults>
  <opensearch:startIndex>0</opensearch:startIndex>
  <opensearch:itemsPerPage>0</opensearch:itemsPerPage>
</feed>
"""

FEED_ERROR = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/api/errors#incorrect_id_format_for_bad-id</id>
    <title>Error</title>
    <summary>incorrect id format for bad-id</summary>
  </entry>
</feed>
"""


def _build_paginated_transport(
    requests_log: list[httpx.Request] | None = None,
    *,
    pages: dict[int, str] | None = None,
    pdf_payloads: dict[str, bytes | int] | None = None,
) -> httpx.MockTransport:
    feed_pages = pages if pages is not None else {0: FEED_PAGE_1, 2: FEED_PAGE_2, 4: FEED_PAGE_3}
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

        if request.url.path == "/api/query":
            start = int(request.url.params.get("start", "0"))
            max_results = int(request.url.params.get("max_results", "100"))
            xml_body = feed_pages.get(start, FEED_EMPTY)
            # Simulate max_results=1 on a 2-entry fixture page if requested.
            if start in feed_pages and max_results == 1 and start == 2:
                return httpx.Response(200, text=FEED_PAGE_3.replace("2401.00005v1", "2401.00003v1"))
            return httpx.Response(200, text=xml_body)

        return httpx.Response(404)

    return httpx.MockTransport(handler)


def test_arxiv_source_is_registered_and_exported() -> None:
    """get_source('arxiv') resolves to a registered ArxivSource instance."""
    assert ArxivSource is ModuleArxivSource
    assert korpus.ArxivSource is ArxivSource
    assert "arxiv" in list_sources()

    source = get_source("arxiv")
    assert isinstance(source, ArxivSource)
    assert isinstance(source, DataSource)
    assert source.name == "arxiv"
    assert source.base_url == ARXIV_API_URL
    source.close()


def test_arxiv_field_mapping_metadata_and_paged_false_vs_true() -> None:
    """Atom XML fields map cleanly to ScientificPaperDocument with mutually exclusive text."""
    transport = _build_paginated_transport()

    with ArxivSource(transport=transport, min_request_interval=0.0, page_size=2) as source:
        unpaged = list(source.stream("transformers", paged=False))
        paged = list(source.stream("transformers", paged=True))

    assert len(unpaged) == 5
    assert len(paged) == 5
    assert all(isinstance(doc, ScientificPaperDocument) for doc in unpaged)

    first = unpaged[0]
    assert first.id == "arxiv:2401.00001v1"
    assert first.source_id == "2401.00001v1"
    assert first.title == "Attention Is Still All You Need"
    assert first.date == dt.datetime(2024, 1, 1, 18, 0, tzinfo=dt.UTC)
    assert first.url == "http://arxiv.org/abs/2401.00001v1"
    assert first.doi == "10.48550/arXiv.2401.00001"
    assert first.body == (
        "We propose a simple transformer architecture.\n\n"
        "Empirical evaluations show strong gains."
    )
    assert first.pages is None
    assert first.extra == {
        "authors": ["Alice Researcher", "Bob Scientist"],
        "categories": ["cs.CL", "cs.LG"],
        "primary_category": "cs.CL",
        "comment": "12 pages, 4 figures",
        "journal_ref": "NeurIPS 2024",
        "pdf_url": "http://arxiv.org/pdf/2401.00001v1",
        "updated": "2024-01-03T12:00:00Z",
    }

    first_paged = paged[0]
    assert first_paged.body is None
    assert first_paged.pages == [
        "We propose a simple transformer architecture.\n\n"
        "Empirical evaluations show strong gains."
    ]

    # Entry 2: old-style ID, fallback to <updated> when <published> absent, no DOI.
    second = unpaged[1]
    assert second.id == "arxiv:hep-th/9901001v2"
    assert second.source_id == "hep-th/9901001v2"
    assert second.date == dt.datetime(1999, 2, 1, 10, 30, tzinfo=dt.UTC)
    assert second.doi is None
    assert second.extra["primary_category"] == "hep-th"

    # Entry 3: DOI extracted from rel="related" link when <arxiv:doi> is omitted.
    third = unpaged[2]
    assert third.doi == "10.1234/paper.three"

    # Entry 4: blank summary yields body=None and pages=None in both modes.
    assert unpaged[3].body is None
    assert unpaged[3].pages is None
    assert paged[3].body is None
    assert paged[3].pages is None


def test_arxiv_pagination_is_lazy_and_stops_at_limit() -> None:
    """Pagination fetches pages lazily, stops cleanly at limit, and avoids extra empty fetches."""
    requests_log: list[httpx.Request] = []
    transport = _build_paginated_transport(requests_log)

    with ArxivSource(transport=transport, min_request_interval=0.0, page_size=2) as source:
        # limit=0 performs zero HTTP calls.
        assert list(source.stream("transformers", limit=0)) == []
        assert len(requests_log) == 0

        # Pulling first item only fetches page 1 (start=0, max_results=2).
        stream_iter = source.stream("transformers", limit=3)
        first_doc = next(stream_iter)
        assert first_doc.source_id == "2401.00001v1"
        assert len(requests_log) == 1
        assert requests_log[0].url.params["start"] == "0"
        assert requests_log[0].url.params["max_results"] == "2"

        # Second item comes from already-fetched page 1.
        second_doc = next(stream_iter)
        assert second_doc.source_id == "hep-th/9901001v2"
        assert len(requests_log) == 1

        # Third item triggers page 2 with batch size capped to remaining limit (1).
        third_doc = next(stream_iter)
        assert third_doc.source_id == "2401.00003v1"
        assert len(requests_log) == 2
        assert requests_log[1].url.params["start"] == "2"
        assert requests_log[1].url.params["max_results"] == "1"

        with pytest.raises(StopIteration):
            next(stream_iter)
        assert len(requests_log) == 2

    # Full stream across 5 totalResults stops after page 3 without a 4th empty call.
    requests_log.clear()
    with ArxivSource(transport=transport, min_request_interval=0.0, page_size=2) as source:
        all_docs = list(source.stream("transformers"))
    assert [doc.source_id for doc in all_docs] == [
        "2401.00001v1",
        "hep-th/9901001v2",
        "2401.00003v1",
        "2401.00004v1",
        "2401.00005v1",
    ]
    assert [(r.url.params["start"], r.url.params["max_results"]) for r in requests_log] == [
        ("0", "2"),
        ("2", "2"),
        ("4", "2"),
    ]


def test_arxiv_pagination_without_opensearch_total_results_stops_on_short_page() -> None:
    """Pagination without totalResults metadata stops cleanly when a partial page arrives."""
    page_1_no_os = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry><id>http://arxiv.org/abs/2401.00001v1</id><title>One</title></entry>
      <entry><id>http://arxiv.org/abs/2401.00002v1</id><title>Two</title></entry>
    </feed>"""
    page_2_no_os = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry><id>http://arxiv.org/abs/2401.00003v1</id><title>Three</title></entry>
    </feed>"""

    requests_log: list[httpx.Request] = []
    transport = _build_paginated_transport(
        requests_log,
        pages={0: page_1_no_os, 2: page_2_no_os},
    )

    with ArxivSource(transport=transport, min_request_interval=0.0, page_size=2) as source:
        docs = list(source.stream("cat:cs.CL"))

    assert [d.source_id for d in docs] == ["2401.00001v1", "2401.00002v1", "2401.00003v1"]
    assert len(requests_log) == 2


def test_arxiv_query_formatting_id_list_and_sort_parameters() -> None:
    """Query formatting, id_list, start, and sort parameters map to arXiv query params."""
    requests_log: list[httpx.Request] = []
    transport = _build_paginated_transport(requests_log, pages={0: FEED_EMPTY, 5: FEED_EMPTY})

    with ArxivSource(transport=transport, min_request_interval=0.0) as source:
        list(source.stream("quantum computing"))
        list(source.stream("cat:cs.CL AND ti:attention"))
        list(source.stream(None, sort_by="submittedDate", sort_order="descending", start=5))
        list(source.stream(id_list=["2401.00001", "2401.00002"]))

    assert requests_log[0].url.params["search_query"] == "all:quantum computing"
    assert requests_log[1].url.params["search_query"] == "cat:cs.CL AND ti:attention"
    assert requests_log[2].url.params["search_query"] == "all:*"
    assert requests_log[2].url.params["sortBy"] == "submittedDate"
    assert requests_log[2].url.params["sortOrder"] == "descending"
    assert requests_log[2].url.params["start"] == "5"
    assert "search_query" not in requests_log[3].url.params
    assert requests_log[3].url.params["id_list"] == "2401.00001,2401.00002"


def test_arxiv_configurable_text_paging_and_pdf_extraction() -> None:
    """Supports chunked abstract pages and optional PDF full-text extraction with fallback."""
    transport = _build_paginated_transport(
        pages={0: FEED_PAGE_1},
        pdf_payloads={
            "http://arxiv.org/pdf/2401.00001v1": b"fake-pdf-1",
            "http://arxiv.org/pdf/hep-th/9901001v2": 404,
        },
    )

    # Abstract text split by text_page_size when paged=True.
    with ArxivSource(
        transport=transport,
        min_request_interval=0.0,
        text_page_size=40,
    ) as source:
        chunked_docs = list(source.stream("transformers", paged=True, limit=1))

    assert chunked_docs[0].body is None
    assert chunked_docs[0].pages is not None
    assert len(chunked_docs[0].pages) >= 2
    assert all(len(page) <= 40 for page in chunked_docs[0].pages)

    # PDF extraction returning per-page strings, with 404 falling back to abstract.
    def fake_pdf_extractor(pdf_bytes: bytes) -> list[str]:
        assert pdf_bytes == b"fake-pdf-1"
        return ["PDF Page 1 content.", "PDF Page 2 content."]

    with ArxivSource(
        transport=transport,
        min_request_interval=0.0,
        text_mode="pdf",
        pdf_extractor=fake_pdf_extractor,
        fallback_to_abstract=True,
    ) as pdf_source:
        pdf_paged = list(pdf_source.stream("transformers", paged=True, limit=2))
        pdf_unpaged = list(pdf_source.stream("transformers", paged=False, limit=1))

    assert pdf_paged[0].body is None
    assert pdf_paged[0].pages == ["PDF Page 1 content.", "PDF Page 2 content."]
    assert pdf_paged[0].extra["abstract"] == (
        "We propose a simple transformer architecture.\n\n"
        "Empirical evaluations show strong gains."
    )
    # Second entry had 404 PDF -> gracefully fell back to abstract.
    assert pdf_paged[1].body is None
    assert pdf_paged[1].pages == ["Abstract for an older arXiv preprint without explicit DOI."]

    # Unpaged PDF mode joins extracted pages into body.
    assert pdf_unpaged[0].pages is None
    assert pdf_unpaged[0].body == "PDF Page 1 content.\n\nPDF Page 2 content."

    # Disabling fallback surfaces SourceNotFoundError on missing PDF.
    with (
        ArxivSource(
            transport=transport,
            min_request_interval=0.0,
            text_mode="pdf",
            pdf_extractor=fake_pdf_extractor,
            fallback_to_abstract=False,
        ) as strict_pdf_source,
        pytest.raises(SourceNotFoundError),
    ):
        list(strict_pdf_source.stream("transformers", limit=2))


def test_arxiv_rate_limiting_defaults_and_deterministic_pacing() -> None:
    """Default rate limit respects arXiv's 3-second interval across consecutive API pages."""
    default_source = ArxivSource()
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

    limiter = RateLimiter(min_interval=3.0, clock=fake_clock, sleep=fake_sleep)
    transport = _build_paginated_transport()

    with ArxivSource(
        transport=transport,
        rate_limiter=limiter,
        page_size=2,
        sleep=fake_sleep,
    ) as source:
        docs = list(source.stream("transformers"))

    assert len(docs) == 5
    # 3 API requests -> 2 inter-request sleeps of 3.0s each.
    assert sleeps == [pytest.approx(3.0), pytest.approx(3.0)]


def test_arxiv_error_handling_and_parameter_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Malformed XML, arXiv error feeds, missing PDF backend, and bad args fail clearly."""
    error_transport = _build_paginated_transport(pages={0: FEED_ERROR})
    with (
        ArxivSource(transport=error_transport, min_request_interval=0.0) as source,
        pytest.raises(SourceFetchError, match="incorrect id format"),
    ):
        list(source.stream("bad"))

    bad_xml_transport = _build_paginated_transport(pages={0: "<feed><unclosed></feed>"})
    with (
        ArxivSource(transport=bad_xml_transport, min_request_interval=0.0) as source,
        pytest.raises(SourceFetchError, match="parse arXiv Atom XML"),
    ):
        list(source.stream("bad"))

    # Missing pypdf with text_mode="pdf" and no pdf_extractor raises KorpusError before PDF fetch.
    requests_log: list[httpx.Request] = []
    pdf_transport = _build_paginated_transport(requests_log, pages={0: FEED_PAGE_1})

    def missing_pypdf(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pypdf":
            raise ImportError("No module named 'pypdf'")
        return original_import_module(name, *args, **kwargs)

    import importlib

    original_import_module = importlib.import_module
    monkeypatch.setattr("korpus.sources.arxiv.importlib.import_module", missing_pypdf)

    with (
        ArxivSource(
            transport=pdf_transport,
            min_request_interval=0.0,
            text_mode="pdf",
            fallback_to_abstract=True,
        ) as source,
        pytest.raises(KorpusError, match="pdf_extractor"),
    ):
        list(source.stream("transformers", limit=1))

    # Only the Atom XML query was made; no PDF download attempt occurred.
    assert len(requests_log) == 1

    # Parameter validation
    with pytest.raises(ValueError, match="page_size"):
        ArxivSource(page_size=0)
    with pytest.raises(ValueError, match="text_page_size"):
        ArxivSource(text_page_size=0)
    with pytest.raises(ValueError, match="default_query"):
        ArxivSource(default_query="   ")
    with pytest.raises(ValueError, match="sort_by"):
        ArxivSource(sort_by="invalid")
    with pytest.raises(ValueError, match="sort_order"):
        ArxivSource(sort_order="sideways")
    with pytest.raises(ValueError, match="text_mode"):
        ArxivSource(text_mode="html")  # type: ignore[arg-type]

    with ArxivSource(transport=pdf_transport, min_request_interval=0.0) as source:
        with pytest.raises(ValueError, match="non-negative"):
            source.stream(limit=-1)
        with pytest.raises(ValueError, match="start"):
            source.stream(start=-1)
        with pytest.raises(ValueError, match="blank"):
            source.stream("   ")
        with pytest.raises(TypeError, match="query must be"):
            source.stream(123)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="blank"):
            source.stream(search="   ")
        with pytest.raises(TypeError, match="search must be"):
            source.stream(search=123)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Invalid search regex pattern"):
            source.stream(id_list=["2401.00001"], search="[unclosed")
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
        with pytest.raises(ValueError, match="id_list"):
            source.stream(id_list=[])
        with pytest.raises(TypeError, match="Unexpected keyword"):
            source.stream(unknown_option=True)


def test_arxiv_unified_since_language_and_native_search_queries() -> None:
    """since, language, and search map cleanly to arXiv search_query and API params."""
    params = inspect.signature(ArxivSource.stream).parameters
    assert "since" in params and params["since"].default is None
    assert "language" in params and params["language"].default is None
    assert "limit" in params and params["limit"].default is None
    assert "search" in params and params["search"].default is None
    assert "include_authors" in params and params["include_authors"].default is False

    requests_log: list[httpx.Request] = []
    transport = _build_paginated_transport(requests_log, pages={0: FEED_EMPTY})

    with ArxivSource(transport=transport, min_request_interval=0.0) as source:
        # 1. since with default_query="all:*"
        list(source.stream(since="2024-03-15"))
        # 2. since as datetime.date with plain query
        list(source.stream("transformers", since=dt.date(2024, 1, 10)))
        # 3. compound OR query wrapped safely when combined with since
        list(source.stream("cat:cs.CL OR cat:cs.LG", since=" 2024-05-01 "))
        # 4. search alone replaces wildcard default_query="all:*"
        list(source.stream(search="  thalamus memory  "))
        # 5. query + search + since combined
        list(source.stream("cat:cs.NC", search="thalamus memory", since="2024-02-01"))
        # 6. id_list + query + since + search still uses native search_query
        list(
            source.stream(
                "cat:cs.CL",
                id_list=["2401.00001"],
                search="thalamus memory",
                since="2024-01-01",
            )
        )

    assert (
        requests_log[0].url.params["search_query"]
        == "all:* AND submittedDate:[202403150000 TO 999912312359]"
    )
    assert (
        requests_log[1].url.params["search_query"]
        == "all:transformers AND submittedDate:[202401100000 TO 999912312359]"
    )
    assert (
        requests_log[2].url.params["search_query"]
        == "(cat:cs.CL OR cat:cs.LG) AND submittedDate:[202405010000 TO 999912312359]"
    )
    assert requests_log[3].url.params["search_query"] == "all:thalamus memory"
    assert (
        requests_log[4].url.params["search_query"]
        == "cat:cs.NC AND all:thalamus memory AND submittedDate:[202402010000 TO 999912312359]"
    )
    assert (
        requests_log[5].url.params["search_query"]
        == "cat:cs.CL AND all:thalamus memory AND submittedDate:[202401010000 TO 999912312359]"
    )
    assert requests_log[5].url.params["id_list"] == "2401.00001"

    # Non-wildcard default_query is preserved when combined with search.
    custom_log: list[httpx.Request] = []
    custom_transport = _build_paginated_transport(custom_log, pages={0: FEED_EMPTY})
    with ArxivSource(
        transport=custom_transport,
        min_request_interval=0.0,
        default_query="cat:q-bio.NC",
    ) as custom_source:
        list(custom_source.stream(search="thalamus memory"))
    assert custom_log[0].url.params["search_query"] == "cat:q-bio.NC AND all:thalamus memory"

    # language is accepted and ignored, returning all matching documents.
    lang_log: list[httpx.Request] = []
    lang_transport = _build_paginated_transport(lang_log)
    with ArxivSource(transport=lang_transport, min_request_interval=0.0, page_size=2) as source:
        all_docs = list(source.stream("transformers"))
        lang_docs = list(source.stream("transformers", language="en"))
        lang_docs_fr = list(source.stream("transformers", language=" FR "))

    assert [d.id for d in lang_docs] == [d.id for d in all_docs]
    assert [d.id for d in lang_docs_fr] == [d.id for d in all_docs]
    assert "language" not in lang_log[3].url.params
    assert lang_log[3].url.params["search_query"] == "all:transformers"


def test_arxiv_id_list_since_empty_fallback_and_client_search_with_limit() -> None:
    """id_list-only lookups return empty on since and filter client-side on search."""
    id_page_1 = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom"
          xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">
      <opensearch:totalResults>5</opensearch:totalResults>
      <opensearch:startIndex>0</opensearch:startIndex>
      <opensearch:itemsPerPage>2</opensearch:itemsPerPage>
      <entry>
        <id>http://arxiv.org/abs/2401.00001v1</id>
        <title>Unrelated Title</title>
        <summary>Baseline vision transformer study.</summary>
      </entry>
      <entry>
        <id>http://arxiv.org/abs/2401.00002v1</id>
        <title>Thalamus Memory in Title Only</title>
        <summary>   </summary>
      </entry>
    </feed>"""
    id_page_2 = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom"
          xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">
      <opensearch:totalResults>5</opensearch:totalResults>
      <opensearch:startIndex>2</opensearch:startIndex>
      <opensearch:itemsPerPage>2</opensearch:itemsPerPage>
      <entry>
        <id>http://arxiv.org/abs/2401.00003v1</id>
        <title>Paper Three</title>
        <summary>Circuits linking THALAMUS Memory pathways.</summary>
      </entry>
      <entry>
        <id>http://arxiv.org/abs/2401.00004v1</id>
        <title>Paper Four</title>
        <summary>Another thalamus memory abstract.</summary>
      </entry>
    </feed>"""
    id_page_3 = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom"
          xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">
      <opensearch:totalResults>5</opensearch:totalResults>
      <opensearch:startIndex>4</opensearch:startIndex>
      <opensearch:itemsPerPage>1</opensearch:itemsPerPage>
      <entry>
        <id>http://arxiv.org/abs/2401.00005v1</id>
        <title>Paper Five</title>
        <summary>Final THALAMUS Memory result.</summary>
      </entry>
    </feed>"""

    requests_log: list[httpx.Request] = []
    transport = _build_paginated_transport(
        requests_log,
        pages={0: id_page_1, 2: id_page_2, 4: id_page_3},
    )
    ids = ["2401.00001v1", "2401.00002v1", "2401.00003v1", "2401.00004v1", "2401.00005v1"]

    with ArxivSource(transport=transport, min_request_interval=0.0, page_size=2) as source:
        # 1. id_list-only + since cannot filter upstream -> empty iterator, 0 HTTP calls.
        assert list(source.stream(id_list=ids, since="2024-01-01")) == []
        assert list(source.stream(id_list=ids, since="2024-01-01", search="thalamus")) == []
        assert len(requests_log) == 0

        # 2. id_list + search + limit=0 -> 0 HTTP calls.
        assert list(source.stream(id_list=ids, search="thalamus memory", limit=0)) == []
        assert len(requests_log) == 0

        # 3. id_list + search + limit=1 applies limit AFTER filtering (fetches pages 1 & 2, stops).
        limited = list(source.stream(id_list=ids, search="thalamus memory", limit=1))
        assert [doc.source_id for doc in limited] == ["2401.00003v1"]
        assert [(r.url.params["start"], r.url.params["max_results"]) for r in requests_log] == [
            ("0", "2"),
            ("2", "2"),
        ]
        assert all("search_query" not in r.url.params for r in requests_log)

        # 4. id_list + search + paged=True + limit=None streams all matches across pages.
        requests_log.clear()
        all_paged = list(source.stream(id_list=ids, search="thalamus memory", paged=True))
        assert [doc.source_id for doc in all_paged] == [
            "2401.00003v1",
            "2401.00004v1",
            "2401.00005v1",
        ]
        assert all(doc.body is None and doc.pages is not None for doc in all_paged)
        assert len(requests_log) == 3


def test_arxiv_include_authors_controls_document_authors_population() -> None:
    """include_authors=False leaves doc.authors=[], while True extracts Atom authors."""
    page_with_edge_authors = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2401.00099v1</id>
        <title>Paper Without Valid Authors</title>
        <author><name>   </name></author>
        <author></author>
      </entry>
    </feed>"""

    transport = _build_paginated_transport()
    edge_transport = _build_paginated_transport(pages={0: page_with_edge_authors})

    with ArxivSource(transport=transport, min_request_interval=0.0, page_size=2) as source:
        docs_default = list(source.stream("transformers"))
        docs_without_authors = list(source.stream("transformers", include_authors=False))
        docs_with_authors = list(source.stream("transformers", include_authors=True))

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

    with ArxivSource(transport=edge_transport, min_request_interval=0.0) as edge_source:
        edge_docs = list(edge_source.stream(include_authors=True))
    assert edge_docs[0].authors == []


def test_arxiv_top_level_korpus_stream_forwards_all_unified_parameters() -> None:
    """korpus.stream('arxiv', ...) forwards since, language, limit, search, include_authors."""
    requests_log: list[httpx.Request] = []
    transport = _build_paginated_transport(requests_log)

    docs = list(
        korpus.stream(
            "arxiv",
            "cat:cs.CL",
            since="2024-01-01",
            language="en",
            limit=2,
            search="thalamus memory",
            include_authors=True,
            source_kwargs={"transport": transport, "min_request_interval": 0.0, "page_size": 5},
        )
    )

    assert len(docs) == 2
    assert docs[0].authors == ["Alice Researcher", "Bob Scientist"]
    assert docs[1].authors == ["Carol Theorist"]
    assert len(requests_log) == 1
    assert (
        requests_log[0].url.params["search_query"]
        == "cat:cs.CL AND all:thalamus memory AND submittedDate:[202401010000 TO 999912312359]"
    )
    assert requests_log[0].url.params["max_results"] == "2"
