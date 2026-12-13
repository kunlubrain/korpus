"""Unit tests for exceptions, HTTP client, rate limiting, pagination, and text helpers."""

import datetime as dt
import itertools
import re
from collections.abc import Generator, Iterator
from email.utils import format_datetime
from typing import Any

import httpx
import pytest

from korpus import (
    Document,
    HttpClient,
    KorpusError,
    RateLimiter,
    RateLimitError,
    ScientificPaperDocument,
    SourceFetchError,
    SourceNotFoundError,
    TextContent,
    UnknownSourceError,
    filter_documents_by_search,
    format_text,
    join_pages,
    matches_search,
    paginate_cursor,
    paginate_offset,
    split_pages,
)
from korpus.exceptions import (
    KorpusError as ExceptionsKorpusError,
)
from korpus.exceptions import (
    RateLimitError as ExceptionsRateLimitError,
)
from korpus.exceptions import (
    SourceFetchError as ExceptionsSourceFetchError,
)
from korpus.exceptions import (
    SourceNotFoundError as ExceptionsSourceNotFoundError,
)
from korpus.http import (
    HttpClient as HttpModuleClient,
)
from korpus.http import (
    RateLimiter as HttpModuleRateLimiter,
)
from korpus.pagination import (
    paginate_cursor as PaginationModuleCursor,
)
from korpus.pagination import (
    paginate_offset as PaginationModuleOffset,
)
from korpus.text import (
    TextContent as TextModuleContent,
)
from korpus.text import (
    filter_documents_by_search as TextModuleFilterDocumentsBySearch,
)
from korpus.text import (
    format_text as TextModuleFormatText,
)
from korpus.text import (
    join_pages as TextModuleJoinPages,
)
from korpus.text import (
    matches_search as TextModuleMatchesSearch,
)
from korpus.text import (
    split_pages as TextModuleSplitPages,
)


def test_top_level_exports_and_exception_hierarchy() -> None:
    """Top-level exports match canonical modules and inherit from KorpusError."""
    assert KorpusError is ExceptionsKorpusError
    assert SourceNotFoundError is ExceptionsSourceNotFoundError
    assert SourceFetchError is ExceptionsSourceFetchError
    assert RateLimitError is ExceptionsRateLimitError
    assert HttpClient is HttpModuleClient
    assert RateLimiter is HttpModuleRateLimiter
    assert TextContent is TextModuleContent
    assert filter_documents_by_search is TextModuleFilterDocumentsBySearch
    assert format_text is TextModuleFormatText
    assert join_pages is TextModuleJoinPages
    assert matches_search is TextModuleMatchesSearch
    assert split_pages is TextModuleSplitPages
    assert paginate_cursor is PaginationModuleCursor
    assert paginate_offset is PaginationModuleOffset

    assert issubclass(SourceNotFoundError, KorpusError)
    assert issubclass(SourceFetchError, KorpusError)
    assert issubclass(RateLimitError, SourceFetchError)
    assert issubclass(RateLimitError, KorpusError)
    assert issubclass(UnknownSourceError, KorpusError)
    assert issubclass(UnknownSourceError, KeyError)


def test_http_client_headers_user_agent_and_convenience_methods() -> None:
    """HttpClient configures User-Agent/headers and decodes JSON, text, and bytes."""
    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        if request.url.path == "/json":
            return httpx.Response(200, json={"ok": True, "q": request.url.params.get("q")})
        if request.url.path == "/text":
            return httpx.Response(200, text="hello korpus")
        if request.url.path == "/bytes":
            return httpx.Response(200, content=b"%PDF-1.4")
        if request.url.path == "/submit" and request.method == "POST":
            return httpx.Response(201, json={"submitted": True})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    with HttpClient(
        base_url="https://api.example.org",
        user_agent="korpus-test/1.0",
        headers={"X-Api-Key": "secret"},
        timeout=10.0,
        transport=transport,
    ) as client:
        assert client.get_json("/json", params={"q": "transformers"}) == {
            "ok": True,
            "q": "transformers",
        }
        assert client.get_text("/text") == "hello korpus"
        assert client.get_bytes("/bytes") == b"%PDF-1.4"
        post_resp = client.post("/submit", json={"item": 1})
        assert post_resp.status_code == 201

    assert len(seen_requests) == 4
    assert seen_requests[0].headers["User-Agent"] == "korpus-test/1.0"
    assert seen_requests[0].headers["X-Api-Key"] == "secret"

    # Default User-Agent is populated automatically when omitted.
    default_ua_seen: list[str] = []

    def ua_handler(request: httpx.Request) -> httpx.Response:
        default_ua_seen.append(request.headers["User-Agent"])
        return httpx.Response(200, text="ok")

    with HttpClient(transport=httpx.MockTransport(ua_handler)) as default_client:
        assert default_client.get_text("https://example.org/ping") == "ok"

    assert default_ua_seen[0].startswith("korpus/")


def test_http_client_retries_5xx_with_exponential_backoff() -> None:
    """HttpClient retries transient 5xx responses using exponential backoff."""
    attempts = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts <= 3:
            return httpx.Response(503 if attempts == 1 else 500, text="busy")
        return httpx.Response(200, json={"attempt": attempts})

    with HttpClient(
        max_retries=3,
        backoff_factor=0.5,
        max_backoff=10.0,
        transport=httpx.MockTransport(handler),
        sleep=sleeps.append,
    ) as client:
        data = client.get_json("https://example.org/work")

    assert data == {"attempt": 4}
    assert attempts == 4
    assert sleeps == [0.5, 1.0, 2.0]


def test_http_client_retries_429_with_retry_after_and_raises_rate_limit_error() -> None:
    """HttpClient respects Retry-After on 429 and raises RateLimitError when exhausted."""
    sleeps: list[float] = []

    def success_after_429(request: httpx.Request) -> httpx.Response:
        if len(sleeps) == 0:
            return httpx.Response(429, headers={"Retry-After": "1.5"})
        return httpx.Response(200, text="recovered")

    with HttpClient(
        max_retries=2,
        backoff_factor=0.25,
        transport=httpx.MockTransport(success_after_429),
        sleep=sleeps.append,
    ) as client:
        assert client.get_text("https://example.org/data") == "recovered"

    assert sleeps == [1.5]

    # Exhausted 429 retries raise RateLimitError (which is also SourceFetchError / KorpusError).
    exhausted_sleeps: list[float] = []
    future_date = format_datetime(dt.datetime.now(dt.UTC) + dt.timedelta(seconds=3))

    def always_429(request: httpx.Request) -> httpx.Response:
        header_val = "2" if len(exhausted_sleeps) == 0 else future_date
        return httpx.Response(429, headers={"Retry-After": header_val})

    with (
        HttpClient(
            max_retries=2,
            max_backoff=5.0,
            transport=httpx.MockTransport(always_429),
            sleep=exhausted_sleeps.append,
        ) as client,
        pytest.raises(RateLimitError) as exc_info,
    ):
        client.get("https://example.org/limited")

    err = exc_info.value
    assert isinstance(err, SourceFetchError)
    assert isinstance(err, KorpusError)
    assert err.status_code == 429
    assert err.attempts == 3
    assert err.url == "https://example.org/limited"
    assert err.retry_after is not None
    assert len(exhausted_sleeps) == 2
    assert exhausted_sleeps[0] == 2.0
    assert 0.0 <= exhausted_sleeps[1] <= 5.0


def test_http_client_retries_timeouts_and_transport_errors() -> None:
    """HttpClient retries TimeoutException and TransportError and wraps exhaustion."""
    timeout_calls = 0
    timeout_sleeps: list[float] = []

    def timeout_then_ok(request: httpx.Request) -> httpx.Response:
        nonlocal timeout_calls
        timeout_calls += 1
        if timeout_calls == 1:
            raise httpx.ReadTimeout("timed out", request=request)
        if timeout_calls == 2:
            raise httpx.ConnectError("connection reset", request=request)
        return httpx.Response(200, text="ok")

    with HttpClient(
        max_retries=2,
        backoff_factor=0.2,
        transport=httpx.MockTransport(timeout_then_ok),
        sleep=timeout_sleeps.append,
    ) as client:
        assert client.get_text("https://example.org/flaky") == "ok"

    assert timeout_calls == 3
    assert timeout_sleeps == [0.2, 0.4]

    # Exhausting timeout retries raises SourceFetchError with attempt count.
    always_timeout_sleeps: list[float] = []

    def always_timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("connect timeout", request=request)

    with (
        HttpClient(
            max_retries=1,
            backoff_factor=0.3,
            transport=httpx.MockTransport(always_timeout),
            sleep=always_timeout_sleeps.append,
        ) as client,
        pytest.raises(SourceFetchError, match="timed out after 2 attempt") as exc_info,
    ):
        client.get("https://example.org/slow")

    assert exc_info.value.attempts == 2
    assert exc_info.value.url == "https://example.org/slow"
    assert always_timeout_sleeps == [0.3]


def test_http_client_error_wrapping_for_404_4xx_5xx_and_invalid_json() -> None:
    """404 raises SourceNotFoundError; other 4xx/5xx and bad JSON raise SourceFetchError."""
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if request.url.path == "/missing":
            return httpx.Response(404)
        if request.url.path == "/forbidden":
            return httpx.Response(403)
        if request.url.path == "/broken":
            return httpx.Response(502)
        if request.url.path == "/bad-json":
            return httpx.Response(200, text="not-json")
        return httpx.Response(200)

    with HttpClient(
        base_url="https://example.org",
        max_retries=2,
        backoff_factor=0.1,
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    ) as client:
        with pytest.raises(SourceNotFoundError) as not_found_exc:
            client.get("/missing")
        assert isinstance(not_found_exc.value, KorpusError)
        assert not_found_exc.value.status_code == 404
        assert calls == 1  # 404 is not retried.

        with pytest.raises(SourceFetchError) as forbidden_exc:
            client.get("/forbidden")
        assert forbidden_exc.value.status_code == 403
        assert forbidden_exc.value.attempts == 1
        assert calls == 2  # 403 is not retried.

        with pytest.raises(SourceFetchError) as server_exc:
            client.get("/broken")
        assert server_exc.value.status_code == 502
        assert server_exc.value.attempts == 3
        assert calls == 5  # 1 initial + 2 retries.

        with pytest.raises(SourceFetchError, match="decode JSON"):
            client.get_json("/bad-json")


def test_rate_limiter_pacing_and_http_client_integration() -> None:
    """RateLimiter spaces consecutive requests deterministically across retries too."""
    current_time = 100.0
    recorded_sleeps: list[float] = []

    def fake_clock() -> float:
        return current_time

    def fake_sleep(seconds: float) -> None:
        nonlocal current_time
        recorded_sleeps.append(seconds)
        current_time += seconds

    limiter = RateLimiter(requests_per_second=2.0, clock=fake_clock, sleep=fake_sleep)
    assert limiter.min_interval == pytest.approx(0.5)

    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(500)
        return httpx.Response(200, text="ok")

    with HttpClient(
        max_retries=1,
        backoff_factor=0.1,
        rate_limiter=limiter,
        transport=httpx.MockTransport(handler),
        sleep=fake_sleep,
    ) as client:
        # First attempt at t=100.0 (no wait), 500 -> backoff sleep 0.1 -> t=100.1.
        # Second attempt acquires limiter: next allowed was 100.5, so sleeps 0.4 -> t=100.5.
        assert client.get_text("https://example.org/paced") == "ok"
        # Third call at t=100.5: next allowed is 101.0, so sleeps 0.5 -> t=101.0.
        assert client.get_text("https://example.org/paced") == "ok"

    assert recorded_sleeps == [pytest.approx(0.1), pytest.approx(0.4), pytest.approx(0.5)]


def test_rate_limiter_and_http_client_validation() -> None:
    """Invalid rate limiter or HttpClient parameters raise clear ValueErrors."""
    noop_limiter = RateLimiter()
    assert noop_limiter.min_interval == 0.0
    assert noop_limiter.acquire() == 0.0

    with pytest.raises(ValueError, match="not both"):
        RateLimiter(requests_per_second=1.0, min_interval=1.0)
    with pytest.raises(ValueError, match="positive"):
        RateLimiter(requests_per_second=0)
    with pytest.raises(ValueError, match="non-negative"):
        RateLimiter(min_interval=-0.1)

    with pytest.raises(ValueError, match="max_retries"):
        HttpClient(max_retries=-1)
    with pytest.raises(ValueError, match="backoff_factor"):
        HttpClient(backoff_factor=-0.5)
    with pytest.raises(ValueError, match="max_backoff"):
        HttpClient(max_backoff=-1.0)
    with pytest.raises(ValueError, match="jitter"):
        HttpClient(jitter=1.5)
    with pytest.raises(ValueError, match="timeout"):
        HttpClient(timeout=0.0)
    with pytest.raises(ValueError, match="not both"):
        HttpClient(rate_limiter=noop_limiter, requests_per_second=2.0)


def test_format_text_from_plain_text_guarantees_mutual_exclusivity() -> None:
    """format_text turns plain text into body XOR pages cleanly."""
    unpaged = format_text("  First paragraph.\n\nSecond paragraph.  ", paged=False)
    assert unpaged == TextContent(body="First paragraph.\n\nSecond paragraph.", pages=None)
    assert (unpaged.body is not None) ^ (unpaged.pages is not None)

    doc_unpaged = Document(id="d1", title="Unpaged", **unpaged.as_dict())
    assert doc_unpaged.body == "First paragraph.\n\nSecond paragraph."
    assert doc_unpaged.pages is None

    # Form-feed separated text splits naturally into pages when paged=True.
    paged_ff = format_text("Page 1 text\fPage 2 text\f  \fPage 3 text", paged=True)
    assert paged_ff == TextContent(
        body=None,
        pages=["Page 1 text", "Page 2 text", "Page 3 text"],
    )
    assert (paged_ff.body is not None) ^ (paged_ff.pages is not None)

    doc_paged = Document(id="d2", title="Paged", **paged_ff.as_dict())
    assert doc_paged.body is None
    assert doc_paged.pages == ["Page 1 text", "Page 2 text", "Page 3 text"]

    # Plain text without form feeds splits cleanly on boundaries when page_size is given.
    chunked = format_text("alpha beta gamma delta", paged=True, page_size=10)
    assert chunked.body is None
    assert chunked.pages == ["alpha beta", "gamma", "delta"]
    assert all(len(p) <= 10 for p in chunked.pages or [])


def test_format_text_from_paged_content_and_empty_inputs() -> None:
    """format_text joins raw pages into body or keeps pages, returning (None, None) if empty."""
    raw_pages = ["  Page one.  ", "", "Page two."]

    as_body = format_text(pages=raw_pages, paged=False)
    assert as_body == TextContent(body="Page one.\n\nPage two.", pages=None)
    assert (as_body.body is not None) ^ (as_body.pages is not None)

    as_pages = format_text(pages=raw_pages, paged=True)
    assert as_pages == TextContent(body=None, pages=["Page one.", "Page two."])
    assert (as_pages.body is not None) ^ (as_pages.pages is not None)

    # Empty or None inputs leave both body and pages as None (valid for Document).
    for empty_case in (
        format_text(None, paged=False),
        format_text(None, paged=True),
        format_text("   ", paged=False),
        format_text("   ", paged=True),
        format_text(pages=[], paged=False),
        format_text(pages=["   ", "\n"], paged=True),
    ):
        assert empty_case == TextContent(body=None, pages=None)
        doc = Document(id="empty", title="Empty", **empty_case.as_dict())
        assert doc.body is None
        assert doc.pages is None

    with pytest.raises(ValueError, match="at most one"):
        format_text("body", pages=["page"])
    with pytest.raises(ValueError, match="page_size"):
        format_text("body", paged=True, page_size=0)


def test_split_pages_and_join_pages_edge_cases() -> None:
    """split_pages and join_pages handle long tokens, custom separators, and validation."""
    assert split_pages("") == []
    assert split_pages("   ") == []
    assert split_pages("abcdefghij", max_chars=4) == ["abcd", "efgh", "ij"]
    assert split_pages("p1|p2||p3", separator="|") == ["p1", "p2", "p3"]
    assert join_pages([" ", ""]) is None
    assert join_pages(["a", "b"], separator=" ") == "a b"

    with pytest.raises(ValueError, match="max_chars"):
        split_pages("abc", max_chars=-1)


def test_pagination_offset_and_cursor_helpers() -> None:
    """paginate_offset and paginate_cursor handle limits, partial pages, and stop cleanly."""
    offset_calls: list[tuple[int, int]] = []
    dataset = list(range(7))

    def fetch_offset(offset: int, batch_limit: int) -> list[int]:
        offset_calls.append((offset, batch_limit))
        return dataset[offset : offset + batch_limit]

    assert list(paginate_offset(fetch_offset, page_size=3)) == [0, 1, 2, 3, 4, 5, 6]
    assert offset_calls == [(0, 3), (3, 3), (6, 3)]

    offset_calls.clear()
    assert list(paginate_offset(fetch_offset, page_size=3, limit=4)) == [0, 1, 2, 3]
    assert offset_calls == [(0, 3), (3, 1)]

    offset_calls.clear()
    assert list(paginate_offset(fetch_offset, page_size=3, limit=0)) == []
    assert offset_calls == []

    # Cursor pagination
    cursor_pages: dict[str | None, tuple[list[str], str | None]] = {
        "*": (["a", "b"], "c2"),
        "c2": (["c", "d"], "c3"),
        "c3": (["e"], None),
    }
    cursor_calls: list[str | None] = []

    def fetch_cursor(cursor: str | None) -> tuple[list[str], str | None]:
        cursor_calls.append(cursor)
        return cursor_pages[cursor]

    assert list(paginate_cursor(fetch_cursor, initial_cursor="*")) == ["a", "b", "c", "d", "e"]
    assert cursor_calls == ["*", "c2", "c3"]

    cursor_calls.clear()
    assert list(paginate_cursor(fetch_cursor, initial_cursor="*", limit=3)) == ["a", "b", "c"]
    assert cursor_calls == ["*", "c2"]

    cursor_calls.clear()
    assert list(paginate_cursor(fetch_cursor, initial_cursor="*", limit=0)) == []
    assert cursor_calls == []

    with pytest.raises(ValueError, match="page_size"):
        list(paginate_offset(fetch_offset, page_size=0))
    with pytest.raises(ValueError, match="start_offset"):
        list(paginate_offset(fetch_offset, start_offset=-1))
    with pytest.raises(ValueError, match="non-negative"):
        list(paginate_cursor(fetch_cursor, limit=-1))


def test_http_client_with_injected_client_does_not_close_external_client() -> None:
    """HttpClient does not close an externally supplied httpx.Client."""
    closed = False

    class TrackingClient(httpx.Client):
        def close(self) -> None:
            nonlocal closed
            closed = True
            super().close()

    external = TrackingClient(transport=httpx.MockTransport(lambda _: httpx.Response(200)))
    try:
        with HttpClient(client=external) as wrapped:
            resp = wrapped.get("https://example.org/test")
            assert resp.status_code == 200
        assert closed is False
    finally:
        external.close()
        assert closed is True


def test_http_client_jitter_stays_within_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """HttpClient applies configured jitter around exponential backoff."""
    sleeps: list[float] = []
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(500)
        return httpx.Response(200)

    monkeypatch.setattr("korpus.http.random.uniform", lambda a, b: b)

    with HttpClient(
        max_retries=1,
        backoff_factor=1.0,
        jitter=0.25,
        transport=httpx.MockTransport(handler),
        sleep=sleeps.append,
    ) as client:
        client.get("https://example.org/jitter")

    assert sleeps == [1.25]


def test_http_client_generic_http_error_wrapping() -> None:
    """Non-transport httpx.HTTPError is wrapped in SourceFetchError without retrying."""
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.TooManyRedirects("too many redirects", request=request)

    with (
        HttpClient(
            max_retries=2,
            transport=httpx.MockTransport(handler),
            sleep=lambda _: None,
        ) as client,
        pytest.raises(SourceFetchError, match="HTTP error"),
    ):
        client.get("https://example.org/loop")

    assert calls == 1


def test_format_text_paged_with_page_size_splits_oversized_raw_pages() -> None:
    """format_text splits oversized raw pages when paged=True and page_size is specified."""
    result: Any = format_text(
        pages=["first second third", "fourth"],
        paged=True,
        page_size=12,
    )
    assert result.body is None
    assert result.pages == ["first second", "third", "fourth"]


def test_matches_search_unpaged_paged_metadata_only_and_regex() -> None:
    """matches_search matches body/pages case-insensitively and handles metadata-only docs."""
    unpaged_doc = Document(
        id="d-body",
        title="Unrelated Title",
        body="Cortico-THALAMUS loops support working Memory.",
    )
    assert matches_search(unpaged_doc, "thalamus") is True
    assert matches_search(unpaged_doc, r"thalamus\s+loops.*memory") is True
    assert matches_search(unpaged_doc, r"\bhippocampus\b") is False

    paged_doc = Document(
        id="d-pages",
        title="Paged Paper",
        pages=["Introduction without match.", "Section on THALAMIC memory circuits."],
    )
    assert matches_search(paged_doc, r"thalamic\s+memory") is True
    assert matches_search(paged_doc, r"^\s*introduction") is True
    assert matches_search(paged_doc, r"cerebellum") is False

    # Metadata-only documents (body=None, pages=None) never raise and return False,
    # even when title contains the term.
    metadata_doc = Document(id="d-meta", title="Thalamus Memory Review")
    assert metadata_doc.body is None
    assert metadata_doc.pages is None
    assert matches_search(metadata_doc, "thalamus") is False

    # Empty body or empty pages also evaluate safely to False.
    assert matches_search(Document(id="d-empty-body", title="Empty", body=""), "thalamus") is False
    assert (
        matches_search(Document(id="d-empty-pages", title="Empty", pages=[]), "thalamus") is False
    )
    assert (
        matches_search(Document(id="d-blank-pages", title="Empty", pages=["", "  "]), "thalamus")
        is False
    )

    # Pre-compiled re.Pattern objects use their configured flags without error.
    assert matches_search(unpaged_doc, re.compile(r"WORKING\s+memory", re.IGNORECASE)) is True
    assert matches_search(unpaged_doc, re.compile(r"WORKING")) is False


def test_matches_search_validation_errors() -> None:
    """matches_search rejects invalid regexes, blank patterns, and non-string patterns."""
    doc = Document(id="d1", title="Test", body="Thalamus memory")

    for bad_regex in ("[unclosed", "(unclosed", "*invalid"):
        with pytest.raises(ValueError, match="Invalid search regex pattern"):
            matches_search(doc, bad_regex)

    for blank in ("", "   "):
        with pytest.raises(ValueError, match="blank"):
            matches_search(doc, blank)

    with pytest.raises(TypeError, match="str or re.Pattern"):
        matches_search(doc, 123)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="str regex pattern"):
        matches_search(doc, re.compile(b"thalamus"))  # type: ignore[arg-type]


def test_filter_documents_by_search_lazy_streaming_and_limits() -> None:
    """filter_documents_by_search streams lazily and enforces limit after filtering."""
    docs = [
        ScientificPaperDocument(
            id="p1",
            title="Paper 1",
            body="First study on THALAMUS pathways.",
            doi="10.1000/1",
        ),
        ScientificPaperDocument(
            id="p2",
            title="Thalamus in title only",
            body=None,
            pages=None,
            doi="10.1000/2",
        ),
        ScientificPaperDocument(
            id="p3",
            title="Paper 3",
            body="Unrelated topic.",
            doi="10.1000/3",
        ),
        ScientificPaperDocument(
            id="p4",
            title="Paper 4",
            pages=["Page one.", "Page two discusses thalamus memory."],
            doi="10.1000/4",
        ),
        ScientificPaperDocument(
            id="p5",
            title="Paper 5",
            body="Another thalamus reference.",
            doi="10.1000/5",
        ),
    ]

    consumed = 0

    def upstream() -> Iterator[ScientificPaperDocument]:
        nonlocal consumed
        for doc in docs:
            consumed += 1
            yield doc

    # limit=0 yields nothing and does not consume any upstream items.
    zero_iter = filter_documents_by_search(upstream(), "thalamus", limit=0)
    assert isinstance(zero_iter, Iterator)
    assert list(zero_iter) == []
    assert consumed == 0

    # limit=None yields all matching documents (unpaged and paged), skipping non-matches/meta-only.
    consumed = 0
    all_iter = filter_documents_by_search(upstream(), r"thalamus(?:\s+memory)?")
    assert consumed == 0  # Lazy before iteration starts.
    all_matches = list(all_iter)
    assert [d.id for d in all_matches] == ["p1", "p4", "p5"]
    assert all(isinstance(d, ScientificPaperDocument) for d in all_matches)
    assert consumed == 5

    # limit=2 stops consuming upstream once 2 matching documents are yielded.
    consumed = 0
    limited_matches = list(filter_documents_by_search(upstream(), "thalamus", limit=2))
    assert [d.id for d in limited_matches] == ["p1", "p4"]
    assert consumed == 4  # Stopped right after p4 without reading p5.

    # search=None passes documents through without text filtering while still enforcing limit.
    consumed = 0
    unfiltered = list(filter_documents_by_search(upstream(), None, limit=2))
    assert [d.id for d in unfiltered] == ["p1", "p2"]
    assert consumed == 2


def test_filter_documents_by_search_eager_validation() -> None:
    """filter_documents_by_search validates limit and search pattern eagerly on call."""
    consumed = 0

    def upstream() -> Iterator[Document]:
        nonlocal consumed
        consumed += 1
        yield Document(id="d1", title="Doc", body="Thalamus")

    with pytest.raises(ValueError, match="non-negative"):
        filter_documents_by_search(upstream(), "thalamus", limit=-1)

    with pytest.raises(ValueError, match="Invalid search regex pattern"):
        filter_documents_by_search(upstream(), "[unclosed", limit=0)

    with pytest.raises(ValueError, match="blank"):
        filter_documents_by_search(upstream(), "   ")

    with pytest.raises(TypeError, match="str or re.Pattern"):
        filter_documents_by_search(upstream(), 42)  # type: ignore[arg-type]

    assert consumed == 0


class _TrackingByteStream(httpx.SyncByteStream):
    """Test stream that records yielded chunk indices and close calls."""

    def __init__(
        self,
        chunks: list[bytes],
        *,
        on_yield: list[int] | None = None,
        on_close: list[bool] | None = None,
        raise_after_chunk: tuple[int, Exception] | None = None,
    ) -> None:
        self._chunks = chunks
        self._on_yield = on_yield
        self._on_close = on_close
        self._raise_after_chunk = raise_after_chunk
        self.closed = False

    def __iter__(self) -> Iterator[bytes]:
        for idx, chunk in enumerate(self._chunks):
            if self._on_yield is not None:
                self._on_yield.append(idx)
            yield chunk
            if self._raise_after_chunk is not None and idx == self._raise_after_chunk[0]:
                raise self._raise_after_chunk[1]

    def close(self) -> None:
        self.closed = True
        if self._on_close is not None:
            self._on_close.append(True)


def test_http_client_stream_context_manager_and_cleanup() -> None:
    """HttpClient.stream yields an open response, sends headers/params, and closes on exit/error."""
    seen_requests: list[httpx.Request] = []
    yielded_chunks: list[int] = []
    close_events: list[bool] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        if request.url.path == "/stream-ok":
            return httpx.Response(
                200,
                stream=_TrackingByteStream(
                    [b"alpha\n", b"beta\n", b"gamma\n"],
                    on_yield=yielded_chunks,
                    on_close=close_events,
                ),
            )
        if request.url.path == "/stream-err":
            return httpx.Response(
                200,
                stream=_TrackingByteStream(
                    [b"part1\n", b"part2\n"],
                    on_close=close_events,
                ),
            )
        return httpx.Response(404)

    with HttpClient(
        base_url="https://stream.example.org",
        user_agent="korpus-stream-test/1.0",
        headers={"X-Client": "streaming"},
        transport=httpx.MockTransport(handler),
    ) as client:
        with client.stream(
            "GET",
            "/stream-ok",
            params={"format": "jsonl"},
            headers={"Accept": "application/x-ndjson"},
        ) as response:
            assert response.status_code == 200
            assert not response.is_closed
            assert yielded_chunks == []  # Body has not been read eagerly on enter.
            lines_iter = response.iter_lines()
            assert next(lines_iter) == "alpha"
            assert yielded_chunks == [0]
            assert close_events == []

        # Exiting the context manager closes the stream without draining remaining chunks.
        assert close_events == [True]
        assert yielded_chunks == [0]

        with (
            pytest.raises(RuntimeError, match="consumer aborted"),
            client.stream("POST", "/stream-err", json={"limit": 2}) as err_response,
        ):
            assert err_response.status_code == 200
            raise RuntimeError("consumer aborted")

        assert close_events == [True, True]

    assert len(seen_requests) == 2
    assert seen_requests[0].headers["User-Agent"] == "korpus-stream-test/1.0"
    assert seen_requests[0].headers["X-Client"] == "streaming"
    assert seen_requests[0].headers["Accept"] == "application/x-ndjson"
    assert seen_requests[0].url.params["format"] == "jsonl"
    assert seen_requests[1].method == "POST"


def test_http_client_iter_lines_lazy_streaming_and_early_close() -> None:
    """HttpClient.iter_lines yields lines lazily and closes the stream on early break."""
    request_count = 0
    yielded_chunks: list[int] = []
    close_events: list[bool] = []
    # Split a multi-byte UTF-8 character across chunk boundary to verify incremental decoding.
    chunks = [
        b'{"id": 1, "text": "caf',
        b'\xc3\xa9"}\n{"id": 2}\n',
        b'{"id": 3}\n{"id": 4}\n',
        b'{"id": 5}\n',
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        return httpx.Response(
            200,
            stream=_TrackingByteStream(
                chunks,
                on_yield=yielded_chunks,
                on_close=close_events,
            ),
        )

    with HttpClient(transport=httpx.MockTransport(handler)) as client:
        lazy_iter = client.iter_lines("https://example.org/corpus.jsonl")
        assert isinstance(lazy_iter, Generator)
        assert request_count == 0  # Lazy before iteration begins.
        assert next(lazy_iter) == '{"id": 1, "text": "café"}'
        assert yielded_chunks == [0, 1]
        assert close_events == []
        lazy_iter.close()
        assert close_events == [True]

        yielded_chunks.clear()
        close_events.clear()
        request_count = 0
        collected: list[str] = []
        for line in client.iter_lines("https://example.org/corpus.jsonl"):
            collected.append(line)
            if len(collected) == 2:
                break

        assert collected == ['{"id": 1, "text": "café"}', '{"id": 2}']
        assert request_count == 1
        assert yielded_chunks == [0, 1]  # Later chunks (2, 3) were never fetched/buffered.
        assert close_events == [True]  # Stream closed immediately upon break.

        # Test islice(limit=2) and full exhaustion as well.
        yielded_chunks.clear()
        close_events.clear()
        limited = list(
            itertools.islice(client.iter_lines("https://example.org/corpus.jsonl"), 2)
        )
        assert limited == ['{"id": 1, "text": "café"}', '{"id": 2}']
        assert yielded_chunks == [0, 1]
        assert close_events == [True]

        yielded_chunks.clear()
        close_events.clear()
        full = list(client.iter_lines("https://example.org/corpus.jsonl"))
        assert len(full) == 5
        assert yielded_chunks == [0, 1, 2, 3]
        assert close_events == [True]


def test_http_client_streaming_rate_limiter_retries_and_error_translation() -> None:
    """Streaming requests honor RateLimiter, Retry-After, backoff, and domain errors."""
    current_time = 10.0
    recorded_sleeps: list[float] = []
    stream_closes: list[bool] = []
    attempts = 0

    def fake_clock() -> float:
        return current_time

    def fake_sleep(seconds: float) -> None:
        nonlocal current_time
        recorded_sleeps.append(seconds)
        current_time += seconds

    limiter = RateLimiter(requests_per_second=2.0, clock=fake_clock, sleep=fake_sleep)

    def retry_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "1.25"},
                stream=_TrackingByteStream([b"rate limited"], on_close=stream_closes),
            )
        if attempts == 2:
            return httpx.Response(
                503,
                stream=_TrackingByteStream([b"unavailable"], on_close=stream_closes),
            )
        return httpx.Response(
            200,
            stream=_TrackingByteStream([b"line-1\n", b"line-2\n"], on_close=stream_closes),
        )

    with HttpClient(
        max_retries=3,
        backoff_factor=0.5,
        max_backoff=10.0,
        rate_limiter=limiter,
        transport=httpx.MockTransport(retry_handler),
        sleep=fake_sleep,
    ) as client:
        lines = list(client.iter_lines("https://example.org/stream"))

    assert lines == ["line-1", "line-2"]
    assert attempts == 3
    # Attempt 1 (t=10.0): 429 Retry-After=1.25 -> sleep 1.25 -> t=11.25.
    # Attempt 2 (t=11.25 >= 10.5): no limiter wait; 503 -> backoff 0.5 * 2^1 = 1.0 -> t=12.25.
    # Attempt 3 (t=12.25 >= 11.75): no limiter wait; 200 OK.
    assert recorded_sleeps == [pytest.approx(1.25), pytest.approx(1.0)]
    # All 3 responses (two failed retryables + final success) were closed cleanly.
    assert stream_closes == [True, True, True]

    # Verify consecutive streaming calls are paced by RateLimiter when requests succeed immediately.
    paced_sleeps: list[float] = []
    paced_time = 0.0

    def paced_clock() -> float:
        return paced_time

    def paced_sleep(seconds: float) -> None:
        nonlocal paced_time
        paced_sleeps.append(seconds)
        paced_time += seconds

    with HttpClient(
        rate_limiter=RateLimiter(requests_per_second=1.0, clock=paced_clock, sleep=paced_sleep),
        transport=httpx.MockTransport(lambda _: httpx.Response(200, text="a\n")),
        sleep=paced_sleep,
    ) as client:
        assert list(client.iter_lines("https://example.org/one")) == ["a"]
        assert list(client.iter_lines("https://example.org/two")) == ["a"]

    assert paced_sleeps == [pytest.approx(1.0)]


def test_http_client_streaming_errors_and_mid_stream_failures() -> None:
    """Streaming translates 404, exhausted 429/5xx/timeouts, 4xx, and mid-stream errors."""
    error_sleeps: list[float] = []
    closed_streams: list[bool] = []
    timeout_attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal timeout_attempts
        if request.url.path == "/404":
            return httpx.Response(
                404,
                stream=_TrackingByteStream([b"missing"], on_close=closed_streams),
            )
        if request.url.path == "/403":
            return httpx.Response(
                403,
                stream=_TrackingByteStream([b"forbidden"], on_close=closed_streams),
            )
        if request.url.path == "/429":
            return httpx.Response(
                429,
                headers={"Retry-After": "2"},
                stream=_TrackingByteStream([b"limited"], on_close=closed_streams),
            )
        if request.url.path == "/503":
            return httpx.Response(
                503,
                stream=_TrackingByteStream([b"down"], on_close=closed_streams),
            )
        if request.url.path == "/timeout":
            timeout_attempts += 1
            if timeout_attempts == 1:
                raise httpx.ReadTimeout("timed out", request=request)
            return httpx.Response(200, text="recovered\n")
        if request.url.path == "/mid-error":
            return httpx.Response(
                200,
                stream=_TrackingByteStream(
                    [b"first\n", b"second\n"],
                    on_close=closed_streams,
                    raise_after_chunk=(0, httpx.ReadError("connection dropped", request=request)),
                ),
            )
        return httpx.Response(200)

    with HttpClient(
        base_url="https://example.org",
        max_retries=1,
        backoff_factor=0.25,
        transport=httpx.MockTransport(handler),
        sleep=error_sleeps.append,
    ) as client:
        with pytest.raises(SourceNotFoundError) as not_found_exc:
            list(client.iter_lines("/404"))
        assert not_found_exc.value.status_code == 404

        with pytest.raises(SourceFetchError) as forbidden_exc, client.stream("GET", "/403"):
            pass  # pragma: no cover
        assert forbidden_exc.value.status_code == 403
        assert forbidden_exc.value.attempts == 1

        with pytest.raises(RateLimitError) as rate_exc:
            list(client.iter_lines("/429"))
        assert rate_exc.value.status_code == 429
        assert rate_exc.value.attempts == 2
        assert rate_exc.value.retry_after == 2.0

        with pytest.raises(SourceFetchError) as server_exc:
            list(client.iter_lines("/503"))
        assert server_exc.value.status_code == 503
        assert server_exc.value.attempts == 2

        assert list(client.iter_lines("/timeout")) == ["recovered"]
        assert timeout_attempts == 2

        mid_iter = client.iter_lines("/mid-error")
        assert next(mid_iter) == "first"
        with pytest.raises(SourceFetchError, match="while streaming") as mid_exc:
            next(mid_iter)
        assert mid_exc.value.status_code == 200

    # 1 (404) + 1 (403) + 2 (429) + 2 (503) + 1 (mid-error) = 7 tracked streams closed.
    assert len(closed_streams) == 7
    assert error_sleeps == [2.0, 0.25, 0.25]
