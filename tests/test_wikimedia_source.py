"""Unit tests for the Wikimedia / Wikipedia data source connector."""

from __future__ import annotations

import datetime as dt
import inspect
import json
from typing import Any

import httpx
import pytest

import korpus
from korpus import (
    DataSource,
    KorpusError,
    RateLimiter,
    RateLimitError,
    SourceFetchError,
    SourceNotFoundError,
    WikimediaSource,
    WikipediaDocument,
    get_source,
    list_sources,
)
from korpus.sources.wikimedia import (
    DEFAULT_MIN_REQUEST_INTERVAL,
    MAX_PAGE_SIZE,
    WIKIMEDIA_API_URL_TEMPLATE,
)
from korpus.sources.wikimedia import (
    WikimediaSource as ModuleWikimediaSource,
)


def _page(
    *,
    pageid: int,
    title: str,
    extract: str | None = None,
    revid: int | None = None,
    timestamp: str | None = None,
    user: str | None = None,
    contributors: list[dict[str, Any]] | None = None,
    fullurl: str | None = None,
    ns: int = 0,
    length: int | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "pageid": pageid,
        "ns": ns,
        "title": title,
    }
    if extract is not None:
        record["extract"] = extract
    if fullurl is not None:
        record["fullurl"] = fullurl
    if length is not None:
        record["length"] = length
    if revid is not None or timestamp is not None or user is not None:
        rev: dict[str, Any] = {}
        if revid is not None:
            rev["revid"] = revid
        if timestamp is not None:
            rev["timestamp"] = timestamp
        if user is not None:
            rev["user"] = user
        record["revisions"] = [rev]
    if contributors is not None:
        record["contributors"] = contributors
    return record


ALL_FIXTURE_PAGES: list[dict[str, Any]] = [
    _page(
        pageid=1001,
        title="Python (programming language)",
        extract="First section on Python.\fSecond section on syntax.",
        revid=9001,
        timestamp="2024-01-10T09:00:00Z",
        user="Alice Editor",
        fullurl="https://en.wikipedia.org/wiki/Python_(programming_language)",
        length=12000,
    ),
    _page(
        pageid=1002,
        title="Thalamus",
        extract="The thalamus is a paired structure in the vertebrate brain.",
        revid=9002,
        timestamp="2024-01-12T15:30:00Z",
        user="Bob Neuro",
        contributors=[{"userid": 1, "name": "Bob Neuro"}, {"userid": 2, "name": "Carol Cortex"}],
        fullurl="https://en.wikipedia.org/wiki/Thalamus",
        length=8400,
    ),
    _page(
        pageid=1003,
        title="Stub Article",
        extract="   ",
        revid=9003,
        timestamp="2024-01-15T12:00:00Z",
        fullurl="https://en.wikipedia.org/wiki/Stub_Article",
    ),
    _page(
        pageid=1004,
        title="Memory consolidation",
        extract="Memory consolidation stabilizes traces after initial acquisition.",
        revid=9004,
        timestamp="2024-01-20T08:45:00Z",
        user="Dana Researcher",
        fullurl="https://en.wikipedia.org/wiki/Memory_consolidation",
    ),
]


def _build_mock_transport(
    requests_log: list[httpx.Request] | None = None,
    *,
    pages_by_lang: dict[str, list[dict[str, Any]]] | None = None,
) -> httpx.MockTransport:
    dataset = pages_by_lang or {"en": ALL_FIXTURE_PAGES}

    def handler(request: httpx.Request) -> httpx.Response:
        if requests_log is not None:
            requests_log.append(request)

        lang = request.url.host.split(".", 1)[0]
        lang_pages = dataset.get(lang, [])
        generator = request.url.params.get("generator", "allpages")

        if generator == "search":
            query = request.url.params.get("gsrsearch", "").strip().lower()
            offset = int(request.url.params.get("gsroffset", "0"))
            batch_limit = int(request.url.params.get("gsrlimit", "20"))
            matched = [
                p
                for p in lang_pages
                if query in p["title"].lower()
                or query in str(p.get("extract", "")).lower()
            ]
            batch = matched[offset : offset + batch_limit]
            next_offset = offset + len(batch)
            payload: dict[str, Any] = {"batchcomplete": True}
            if batch:
                payload["query"] = {"pages": batch}
            if next_offset < len(matched):
                payload["continue"] = {"gsroffset": next_offset, "continue": "-||"}
            return httpx.Response(200, json=payload)

        # generator == "allpages"
        gapcontinue = request.url.params.get("gapcontinue")
        batch_limit = int(request.url.params.get("gaplimit", "20"))
        start_idx = 0
        if gapcontinue is not None:
            for idx, item in enumerate(lang_pages):
                if item["title"] == gapcontinue:
                    start_idx = idx
                    break
            else:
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

    return httpx.MockTransport(handler)


def test_wikimedia_registration_exports_and_content_type_validation() -> None:
    """WikimediaSource is registered as 'wikimedia' and validates content_type."""
    assert WikimediaSource is ModuleWikimediaSource
    assert "wikimedia" in list_sources()
    assert WIKIMEDIA_API_URL_TEMPLATE == "https://{language}.wikipedia.org/w/api.php"

    source = get_source("wikimedia")
    try:
        assert isinstance(source, DataSource)
        assert isinstance(source, WikimediaSource)
        assert source.name == "wikimedia"
        assert source.content_type == "wikipedia"
        assert source.language == "en"
        assert "korpus/" in source.user_agent
    finally:
        if isinstance(source, WikimediaSource):
            source.close()

    with WikimediaSource(content_type=" Wikipedia ") as normalized:
        assert normalized.content_type == "wikipedia"

    for invalid_ct in ("books", "arxiv", "", "   ", 123):
        with pytest.raises(ValueError, match="Unsupported content_type"):
            WikimediaSource(content_type=invalid_ct)  # type: ignore[arg-type]

    with WikimediaSource(min_request_interval=0.0) as src, pytest.raises(
        ValueError, match="Unsupported content_type"
    ):
        src.stream(content_type="books")


def test_wikimedia_cursor_pagination_and_generator_modes() -> None:
    """Streams lazily across MediaWiki continue tokens for search and allpages."""
    requests_log: list[httpx.Request] = []
    transport = _build_mock_transport(requests_log)

    with WikimediaSource(
        transport=transport,
        min_request_interval=0.0,
        page_size=2,
    ) as source:
        # generator=allpages when query is None
        iterator = source.stream()
        assert len(requests_log) == 0

        first = next(iterator)
        assert len(requests_log) == 1
        assert requests_log[0].url.params["generator"] == "allpages"
        assert requests_log[0].url.params["gapnamespace"] == "0"
        assert requests_log[0].url.params["gapfilterredir"] == "nonredirects"
        assert requests_log[0].url.params["gaplimit"] == "2"
        assert first.id == "wikimedia:en:1001"

        second = next(iterator)
        assert second.id == "wikimedia:en:1002"
        # Still only 1 HTTP request for first page of 2 items.
        assert len(requests_log) == 1

        remaining = list(iterator)
        assert [doc.id for doc in remaining] == ["wikimedia:en:1003", "wikimedia:en:1004"]
        assert len(requests_log) == 2
        assert requests_log[1].url.params["gapcontinue"] == "Stub Article"

        # generator=search when query is provided
        requests_log.clear()
        search_docs = list(source.stream("thalamus"))
        assert [doc.id for doc in search_docs] == ["wikimedia:en:1002"]
        assert len(requests_log) == 1
        assert requests_log[0].url.params["generator"] == "search"
        assert requests_log[0].url.params["gsrsearch"] == "thalamus"
        assert requests_log[0].url.params["gsrnamespace"] == "0"

        # Empty search result without query/pages returns [] cleanly.
        requests_log.clear()
        assert list(source.stream("nonexistent_topic")) == []
        assert len(requests_log) == 1


def test_wikimedia_field_mapping_and_paged_modes() -> None:
    """Maps WikipediaDocument fields accurately and enforces body/pages mutual exclusivity."""
    transport = _build_mock_transport()

    with WikimediaSource(transport=transport, min_request_interval=0.0, page_size=2) as source:
        unpaged = list(source.stream(paged=False))
        paged = list(source.stream(paged=True))

    assert len(unpaged) == 4
    assert len(paged) == 4
    assert all(isinstance(doc, WikipediaDocument) for doc in unpaged)

    first = unpaged[0]
    assert first.id == "wikimedia:en:1001"
    assert first.source_id == "1001"
    assert first.title == "Python (programming language)"
    assert first.date == dt.datetime(2024, 1, 10, 9, 0, tzinfo=dt.UTC)
    assert first.url == "https://en.wikipedia.org/wiki/Python_(programming_language)"
    assert first.language == "en"
    assert first.page_id == 1001
    assert first.revision_id == 9001
    assert first.body == "First section on Python.\fSecond section on syntax."
    assert first.pages is None
    assert first.authors == []
    assert first.extra == {"namespace": 0, "length": 12000}

    first_paged = paged[0]
    assert first_paged.body is None
    assert first_paged.pages == ["First section on Python.", "Second section on syntax."]
    assert first_paged.id == first.id
    assert first_paged.page_id == first.page_id
    assert first_paged.revision_id == first.revision_id
    assert first_paged.extra == first.extra

    # Blank extract leaves both body and pages None.
    assert unpaged[2].body is None
    assert unpaged[2].pages is None
    assert paged[2].body is None
    assert paged[2].pages is None

    # text_page_size further splits long article text into bounded pages.
    with WikimediaSource(
        transport=transport,
        min_request_interval=0.0,
        text_page_size=25,
    ) as chunked_source:
        chunked = list(chunked_source.stream("memory", paged=True))
    assert chunked[0].body is None
    assert chunked[0].pages is not None
    assert len(chunked[0].pages) >= 2
    assert all(len(p) <= 25 for p in chunked[0].pages)


def test_wikimedia_formatversion1_and_prop_continuation_merging() -> None:
    """Supports formatversion=1 dict pages, URL fallback, and excontinue batch merging."""
    calls: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        calls.append(params)
        if "excontinue" not in params:
            # First response: formatversion=1 dict pages, extract only on page 1, no batchcomplete.
            return httpx.Response(
                200,
                json={
                    "continue": {"excontinue": "1", "continue": "||"},
                    "query": {
                        "pages": {
                            "20": {
                                "pageid": 20,
                                "index": 2,
                                "ns": 0,
                                "title": "Second Result",
                                "lastrevid": 502,
                                "missing": False,
                            },
                            "10": {
                                "pageid": 10,
                                "index": 1,
                                "ns": 0,
                                "title": "First Result",
                                "extract": "Extract for first.",
                                "revisions": [
                                    {"revid": 501, "timestamp": "2024-02-01T00:00:00Z"}
                                ],
                            },
                            "99": {
                                "ns": 0,
                                "title": "Missing Page",
                                "missing": "",
                            },
                        }
                    },
                },
            )
        # Second response completes the batch with extract for page 20.
        return httpx.Response(
            200,
            json={
                "batchcomplete": "",
                "query": {
                    "pages": {
                        "20": {
                            "pageid": 20,
                            "index": 2,
                            "ns": 0,
                            "title": "Second Result",
                            "extract": "Extract for second.",
                            "revisions": [{"revid": 502, "timestamp": "2024-02-02T00:00:00Z"}],
                        },
                        "10": {
                            "pageid": 10,
                            "index": 1,
                            "ns": 0,
                            "title": "First Result",
                        },
                    }
                },
            },
        )

    with WikimediaSource(
        transport=httpx.MockTransport(handler),
        min_request_interval=0.0,
        page_size=2,
    ) as source:
        docs = list(source.stream("result"))

    assert len(calls) == 2
    assert calls[1]["excontinue"] == "1"
    assert [doc.title for doc in docs] == ["First Result", "Second Result"]
    assert docs[0].body == "Extract for first."
    assert docs[1].body == "Extract for second."
    assert docs[0].url == "https://en.wikipedia.org/wiki/First_Result"
    assert docs[1].url == "https://en.wikipedia.org/wiki/Second_Result"


def test_wikimedia_since_language_limit_search_and_include_authors() -> None:
    """Enforces since, language, limit, search regex fallback, and include_authors."""
    requests_log: list[httpx.Request] = []
    pages_by_lang = {
        "en": ALL_FIXTURE_PAGES,
        "fr": [
            _page(
                pageid=2001,
                title="Python (langage)",
                extract="Python est un langage de programmation.",
                revid=8001,
                timestamp="2024-03-01T10:00:00Z",
                user="PierreWiki",
                fullurl="https://fr.wikipedia.org/wiki/Python_(langage)",
            )
        ],
    }
    transport = _build_mock_transport(requests_log, pages_by_lang=pages_by_lang)

    with WikimediaSource(transport=transport, min_request_interval=0.0, page_size=2) as source:
        # limit=0 yields nothing with zero HTTP calls.
        assert list(source.stream(limit=0)) == []
        assert len(requests_log) == 0

        # limit=1 caps upstream request batch size and yields 1 doc.
        limited = list(source.stream(limit=1))
        assert [doc.id for doc in limited] == ["wikimedia:en:1001"]
        assert requests_log[0].url.params["gaplimit"] == "1"
        assert requests_log[0].url.params["rvprop"] == "ids|timestamp"

        # since filters inclusively by revision timestamp and respects limit.
        requests_log.clear()
        since_docs = list(source.stream(since="2024-01-12", limit=2))
        assert [doc.id for doc in since_docs] == ["wikimedia:en:1002", "wikimedia:en:1003"]

        since_date_docs = list(source.stream(since=dt.date(2024, 1, 20)))
        assert [doc.id for doc in since_date_docs] == ["wikimedia:en:1004"]

        # include_revisions=False disables date filtering -> empty_stream without HTTP calls.
        requests_log.clear()
        assert list(source.stream(since="2024-01-01", include_revisions=False)) == []
        assert len(requests_log) == 0

        # language is normalized and targets https://{lang}.wikipedia.org/w/api.php.
        requests_log.clear()
        fr_docs = list(source.stream(language=" FR "))
        assert len(fr_docs) == 1
        assert fr_docs[0].language == "fr"
        assert fr_docs[0].id == "wikimedia:fr:2001"
        assert str(requests_log[0].url).startswith("https://fr.wikipedia.org/w/api.php")

        # search filters case-insensitively across body and pages while respecting limit.
        for paged in (False, True):
            search_docs = list(
                source.stream(
                    paged=paged,
                    search=r"vertebrate\s+brain|initial\s+acquisition",
                    limit=1,
                )
            )
            assert [doc.id for doc in search_docs] == ["wikimedia:en:1002"]

        # include_authors=False leaves [], include_authors=True populates deduplicated authors.
        no_authors = list(source.stream())
        assert all(doc.authors == [] for doc in no_authors)

        with_authors = list(source.stream(include_authors=True))
        assert with_authors[0].authors == ["Alice Editor"]
        assert with_authors[1].authors == ["Bob Neuro", "Carol Cortex"]
        assert with_authors[2].authors == []
        assert with_authors[3].authors == ["Dana Researcher"]


def test_wikimedia_rate_limiting_user_agent_and_429_5xx_backoff() -> None:
    """Enforces configurable RateLimiter delays, descriptive User-Agent, and 429/5xx backoff."""
    with WikimediaSource() as default_source:
        assert default_source._client._rate_limiter is not None
        assert default_source._client._rate_limiter.min_interval == pytest.approx(
            DEFAULT_MIN_REQUEST_INTERVAL
        )
        assert "korpus/" in default_source.user_agent

    # Deterministic pacing with requests_per_second (0.2s per request).
    now = 0.0
    rate_sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        rate_sleeps.append(seconds)
        now += seconds

    requests_log: list[httpx.Request] = []
    transport = _build_mock_transport(requests_log)

    with WikimediaSource(
        transport=transport,
        requests_per_second=5.0,
        page_size=2,
        user_agent="my-korpus-research-bot/1.0 (mailto:research@example.org)",
        sleep=fake_sleep,
    ) as rps_source:
        assert rps_source._client._rate_limiter is not None
        assert rps_source._client._rate_limiter.min_interval == pytest.approx(0.2)
        docs = list(rps_source.stream())

    assert len(docs) == 4
    assert len(requests_log) == 2
    assert (
        requests_log[0].headers["User-Agent"]
        == "my-korpus-research-bot/1.0 (mailto:research@example.org)"
    )

    # Explicit RateLimiter with deterministic clock proves exact inter-request delay.
    clock_now = 100.0
    limiter_sleeps: list[float] = []

    def fake_clock() -> float:
        return clock_now

    def fake_limiter_sleep(seconds: float) -> None:
        nonlocal clock_now
        limiter_sleeps.append(seconds)
        clock_now += seconds

    limiter = RateLimiter(min_interval=0.75, clock=fake_clock, sleep=fake_limiter_sleep)
    with WikimediaSource(
        transport=transport,
        rate_limiter=limiter,
        page_size=2,
        sleep=fake_limiter_sleep,
    ) as paced_source:
        assert len(list(paced_source.stream())) == 4
    assert limiter_sleeps == [pytest.approx(0.75)]

    # Exponential backoff with Retry-After on HTTP 429 and HTTP 5xx.
    backoff_sleeps: list[float] = []
    attempt = 0

    def flaky_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            return httpx.Response(429, headers={"Retry-After": "1.5"})
        if attempt == 2:
            return httpx.Response(503)
        if attempt == 3:
            return httpx.Response(500)
        return httpx.Response(
            200,
            json={"batchcomplete": True, "query": {"pages": [ALL_FIXTURE_PAGES[0]]}},
        )

    with WikimediaSource(
        transport=httpx.MockTransport(flaky_handler),
        min_request_interval=0.0,
        max_retries=3,
        backoff_factor=0.5,
        max_backoff=10.0,
        jitter=0.0,
        sleep=backoff_sleeps.append,
    ) as retry_source:
        recovered = list(retry_source.stream(limit=1))

    assert len(recovered) == 1
    assert attempt == 4
    # Attempt 1 -> Retry-After 1.5; attempt 2 (index 1) -> 0.5 * 2^1 = 1.0; attempt 3 -> 2.0.
    assert backoff_sleeps == [1.5, 1.0, 2.0]

    # Exhausted 429 raises RateLimitError.
    def always_429(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "0.25"})

    with (
        WikimediaSource(
            transport=httpx.MockTransport(always_429),
            min_request_interval=0.0,
            max_retries=1,
            sleep=lambda _: None,
        ) as limited_source,
        pytest.raises(RateLimitError) as exc_info,
    ):
        list(limited_source.stream())
    assert exc_info.value.status_code == 429
    assert exc_info.value.attempts == 2


def test_wikimedia_error_handling_validation_and_korpus_stream(tmp_path: Any) -> None:
    """Validates parameters, wraps API/HTTP errors, writes nothing to disk, and integrates."""
    # Parameter validation on __init__
    with pytest.raises(ValueError, match="base_url"):
        WikimediaSource(base_url="   ")
    with pytest.raises(ValueError, match="page_size"):
        WikimediaSource(page_size=0)
    with pytest.raises(ValueError, match="page_size"):
        WikimediaSource(page_size=MAX_PAGE_SIZE + 1)
    with pytest.raises(ValueError, match="text_page_size"):
        WikimediaSource(text_page_size=0)
    with pytest.raises(ValueError, match="user_agent"):
        WikimediaSource(user_agent="   ")
    with pytest.raises(TypeError, match="user_agent must be"):
        WikimediaSource(user_agent=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at most one"):
        WikimediaSource(requests_per_second=1.0, min_request_interval=1.0)
    with pytest.raises(ValueError, match="blank"):
        WikimediaSource(language="   ")

    # API error payloads and HTTP error wrapping
    def error_handler(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("gsrsearch") == "bad":
            return httpx.Response(
                200,
                json={"error": {"code": "badsearch", "info": "Invalid search query"}},
            )
        if request.url.params.get("gsrsearch") == "malformed":
            return httpx.Response(200, json={"query": {"pages": "not-a-list"}})
        if request.url.params.get("gsrsearch") == "missingid":
            return httpx.Response(200, json={"query": {"pages": [{"ns": 0}]}})
        return httpx.Response(404)

    with WikimediaSource(
        transport=httpx.MockTransport(error_handler),
        min_request_interval=0.0,
    ) as source:
        with pytest.raises(SourceFetchError, match="Invalid search query"):
            list(source.stream("bad"))
        with pytest.raises(SourceFetchError, match="query.pages"):
            list(source.stream("malformed"))
        with pytest.raises(SourceFetchError, match="missing required"):
            list(source.stream("missingid"))
        with pytest.raises(SourceNotFoundError) as not_found:
            list(source.stream("notfound"))
        assert isinstance(not_found.value, KorpusError)

        # Eager stream() validation
        with pytest.raises(ValueError, match="non-negative"):
            source.stream(limit=-1)
        with pytest.raises(ValueError, match="blank"):
            source.stream("   ")
        with pytest.raises(TypeError, match="query must be"):
            source.stream(123)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="YYYY-MM-DD"):
            source.stream(since="2024/01/01")
        with pytest.raises(ValueError, match="blank"):
            source.stream(language="   ")
        with pytest.raises(ValueError, match="blank"):
            source.stream(search="   ")
        with pytest.raises(ValueError, match="Invalid search regex"):
            source.stream(search="[unclosed")
        with pytest.raises(ValueError, match="blank"):
            source.stream(cursor="   ")
        with pytest.raises(ValueError, match="Invalid cursor JSON"):
            source.stream(cursor="{bad-json")
        with pytest.raises(TypeError, match="Unexpected keyword"):
            source.stream(unknown_param=True)

    # Signature matches DataSource.stream unified parameters
    params = inspect.signature(WikimediaSource.stream).parameters
    assert "since" in params and params["since"].default is None
    assert "language" in params and params["language"].default is None
    assert "limit" in params and params["limit"].default is None
    assert "search" in params and params["search"].default is None
    assert "include_authors" in params and params["include_authors"].default is False

    # Top-level korpus.stream("wikimedia", ...) works and writes nothing to disk.
    transport = _build_mock_transport()
    docs = list(
        korpus.stream(
            "wikimedia",
            paged=True,
            since="2024-01-11",
            language="en",
            limit=1,
            search=r"vertebrate\s+brain",
            include_authors=True,
            source_kwargs={"transport": transport, "min_request_interval": 0.0, "page_size": 2},
        )
    )
    assert len(docs) == 1
    doc = docs[0]
    assert isinstance(doc, WikipediaDocument)
    assert doc.id == "wikimedia:en:1002"
    assert doc.authors == ["Bob Neuro", "Carol Cortex"]
    assert doc.body is None
    assert doc.pages == ["The thalamus is a paired structure in the vertebrate brain."]
    assert list(tmp_path.iterdir()) == []

    # Cursor continuation string passed directly works for both allpages and search.
    with WikimediaSource(transport=transport, min_request_interval=0.0) as cursor_source:
        resumed = list(cursor_source.stream(cursor=json.dumps({"gapcontinue": "Thalamus"})))
        assert [d.id for d in resumed] == [
            "wikimedia:en:1002",
            "wikimedia:en:1003",
            "wikimedia:en:1004",
        ]
