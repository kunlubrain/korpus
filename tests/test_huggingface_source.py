"""Unit tests for the HuggingFace Datasets Server data source connector."""

from __future__ import annotations

import datetime as dt
import inspect
from typing import Any

import httpx
import pytest

import korpus
from korpus import (
    DataSource,
    Document,
    HuggingFaceSource,
    KorpusError,
    RateLimiter,
    RateLimitError,
    SourceFetchError,
    SourceNotFoundError,
    WikipediaDocument,
    get_source,
    list_sources,
)
from korpus.sources.huggingface import (
    DEFAULT_MIN_REQUEST_INTERVAL,
    DEFAULT_WIKIPEDIA_SNAPSHOT,
    HUGGINGFACE_API_URL,
    MAX_PAGE_SIZE,
    WIKIPEDIA_DATASET,
)
from korpus.sources.huggingface import (
    HuggingFaceSource as ModuleHuggingFaceSource,
)


def _hf_row(
    row_idx: int,
    *,
    row_id: str | int | None = None,
    title: str | None = None,
    text: str | None = None,
    pages: list[str] | None = None,
    url: str | None = None,
    date: str | None = None,
    timestamp: str | None = None,
    language: str | None = None,
    authors: Any = None,
    contributors: Any = None,
    revid: int | None = None,
    truncated_cells: list[str] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {}
    if row_id is not None:
        row["id"] = row_id
    if title is not None:
        row["title"] = title
    if text is not None:
        row["text"] = text
    if pages is not None:
        row["pages"] = pages
    if url is not None:
        row["url"] = url
    if date is not None:
        row["date"] = date
    if timestamp is not None:
        row["timestamp"] = timestamp
    if language is not None:
        row["language"] = language
    if authors is not None:
        row["authors"] = authors
    if contributors is not None:
        row["contributors"] = contributors
    if revid is not None:
        row["revid"] = revid

    entry: dict[str, Any] = {"row_idx": row_idx, "row": row}
    if truncated_cells is not None:
        entry["truncated_cells"] = truncated_cells
    return entry


WIKI_EN_ROWS: list[dict[str, Any]] = [
    _hf_row(
        0,
        row_id="12",
        title="Anarchism",
        text="Anarchism is a political philosophy.\fIt opposes hierarchical authority.",
        url="https://en.wikipedia.org/wiki/Anarchism",
        timestamp="2024-01-10T09:00:00Z",
        authors=["Alice Editor", "Bob Wiki"],
        revid=7001,
    ),
    _hf_row(
        1,
        row_id="25",
        title="Thalamus",
        text="The thalamus is a paired structure in the vertebrate brain.",
        url="https://en.wikipedia.org/wiki/Thalamus",
        timestamp="2024-01-12T15:30:00Z",
        contributors=[{"name": "Carol Neuro"}, {"user": "Bob Wiki"}],
        revid=7002,
    ),
    _hf_row(
        2,
        row_id="39",
        title="Stub Article",
        text="   ",
        url="https://en.wikipedia.org/wiki/Stub_Article",
        timestamp="2024-01-15T12:00:00Z",
        revid=7003,
    ),
    _hf_row(
        3,
        row_id="44",
        title="Memory consolidation",
        text="Memory consolidation stabilizes traces after initial acquisition.",
        url="https://en.wikipedia.org/wiki/Memory_consolidation",
        timestamp="2024-01-20T08:45:00Z",
        authors="Dana Researcher",
        revid=7004,
    ),
]

WIKI_FR_ROWS: list[dict[str, Any]] = [
    _hf_row(
        0,
        row_id="201",
        title="Thalamus (cerveau)",
        text="Le thalamus est une structure cérébrale paire.",
        url="https://fr.wikipedia.org/wiki/Thalamus_(cerveau)",
        timestamp="2024-02-01T10:00:00Z",
        authors=["Pierre Wiki"],
        revid=8001,
    )
]

CUSTOM_BOOK_NOTES_ROWS: list[dict[str, Any]] = [
    _hf_row(
        0,
        row_id="note-1",
        title="Distributed Systems Notes",
        pages=["Chapter 1: Consensus.", "Chapter 2: Raft and Paxos."],
        url="https://example.org/notes/1",
        date="2024-03-01",
        language="en",
        authors=["Ada Systems"],
    ),
    _hf_row(
        1,
        row_id="note-2",
        title="Systèmes Distribués",
        text="Notes sur les systèmes distribués.",
        url="https://example.org/notes/2",
        date="2024-03-05",
        language="fr",
        authors=["Jean Réseau"],
    ),
    _hf_row(
        2,
        row_id="note-3",
        title="Database Internals",
        text="B-trees and LSM trees compared.",
        url="https://example.org/notes/3",
        date="2024-03-10",
        language="en",
    ),
]


def _build_mock_transport(
    requests_log: list[httpx.Request] | None = None,
    *,
    datasets: dict[tuple[str, str, str], list[dict[str, Any]]] | None = None,
    splits_by_dataset: dict[str, list[dict[str, str]]] | None = None,
    features_by_key: dict[tuple[str, str, str], list[dict[str, Any]]] | None = None,
) -> httpx.MockTransport:
    store: dict[tuple[str, str, str], list[dict[str, Any]]] = datasets or {
        (WIKIPEDIA_DATASET, f"{DEFAULT_WIKIPEDIA_SNAPSHOT}.en", "train"): WIKI_EN_ROWS,
        (WIKIPEDIA_DATASET, f"{DEFAULT_WIKIPEDIA_SNAPSHOT}.fr", "train"): WIKI_FR_ROWS,
        ("org/custom-notes", "default", "train"): CUSTOM_BOOK_NOTES_ROWS,
    }
    splits_store: dict[str, list[dict[str, str]]] = splits_by_dataset or {
        WIKIPEDIA_DATASET: [
            {"dataset": WIKIPEDIA_DATASET, "config": "20231101.en", "split": "train"},
            {"dataset": WIKIPEDIA_DATASET, "config": "20231101.fr", "split": "train"},
        ],
        "org/custom-notes": [
            {"dataset": "org/custom-notes", "config": "default", "split": "train"},
            {"dataset": "org/custom-notes", "config": "default", "split": "validation"},
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if requests_log is not None:
            requests_log.append(request)

        path = request.url.path
        params = request.url.params
        dataset = params.get("dataset", "")

        if path == "/splits":
            if dataset not in splits_store:
                return httpx.Response(404, json={"error": f"Dataset {dataset} not found"})
            return httpx.Response(
                200,
                json={"splits": splits_store[dataset], "pending": [], "failed": []},
            )

        config = params.get("config", "")
        split = params.get("split", "")
        key = (dataset, config, split)
        all_rows = store.get(key, [])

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

        payload: dict[str, Any] = {
            "rows": batch,
            "num_rows_total": len(matched),
            "num_rows_per_page": length,
            "partial": False,
        }
        if features_by_key and key in features_by_key:
            payload["features"] = features_by_key[key]
        return httpx.Response(200, json=payload)

    return httpx.MockTransport(handler)


def test_huggingface_registration_exports_and_content_type_validation() -> None:
    """HuggingFaceSource is registered as 'huggingface' and validates content_type."""
    assert HuggingFaceSource is ModuleHuggingFaceSource
    assert "huggingface" in list_sources()
    assert HUGGINGFACE_API_URL == "https://datasets-server.huggingface.co"

    source = get_source("huggingface")
    try:
        assert isinstance(source, DataSource)
        assert isinstance(source, HuggingFaceSource)
        assert source.name == "huggingface"
        assert source.content_type == "wikipedia"
        assert source.dataset == WIKIPEDIA_DATASET
        assert source.language == "en"
        assert "korpus/" in source.user_agent
    finally:
        if isinstance(source, HuggingFaceSource):
            source.close()

    with HuggingFaceSource(content_type=" Wikipedia ") as normalized:
        assert normalized.content_type == "wikipedia"
        assert normalized.dataset == WIKIPEDIA_DATASET

    with HuggingFaceSource(dataset="org/custom-notes") as custom_ds:
        assert custom_ds.content_type is None
        assert custom_ds.dataset == "org/custom-notes"
        assert custom_ds.language is None

    for invalid_ct in ("books", "arxiv", "", "   ", 123, None):
        with pytest.raises(ValueError, match="Unsupported content_type"):
            HuggingFaceSource(content_type=invalid_ct)  # type: ignore[arg-type]

    with HuggingFaceSource(min_request_interval=0.0) as src, pytest.raises(
        ValueError, match="Unsupported content_type"
    ):
        src.stream(content_type="books")


def test_huggingface_offset_pagination_rows_and_search() -> None:
    """Streams lazily via paginate_offset across /rows and /search without disk writes."""
    requests_log: list[httpx.Request] = []
    transport = _build_mock_transport(requests_log)

    with HuggingFaceSource(
        transport=transport,
        min_request_interval=0.0,
        page_size=2,
    ) as source:
        iterator = source.stream()
        assert len(requests_log) == 0

        first = next(iterator)
        assert len(requests_log) == 1
        assert requests_log[0].url.path == "/rows"
        assert requests_log[0].url.params["dataset"] == WIKIPEDIA_DATASET
        assert requests_log[0].url.params["config"] == f"{DEFAULT_WIKIPEDIA_SNAPSHOT}.en"
        assert requests_log[0].url.params["split"] == "train"
        assert requests_log[0].url.params["offset"] == "0"
        assert requests_log[0].url.params["length"] == "2"
        assert first.id == "huggingface:wikipedia:en:12"

        second = next(iterator)
        assert second.id == "huggingface:wikipedia:en:25"
        assert len(requests_log) == 1

        remaining = list(iterator)
        assert [doc.id for doc in remaining] == [
            "huggingface:wikipedia:en:39",
            "huggingface:wikipedia:en:44",
        ]
        assert len(requests_log) == 2
        assert requests_log[1].url.params["offset"] == "2"
        assert requests_log[1].url.params["length"] == "2"

        # Custom start offset resumes from offset=2.
        requests_log.clear()
        resumed = list(source.stream(offset=2))
        assert [doc.id for doc in resumed] == [
            "huggingface:wikipedia:en:39",
            "huggingface:wikipedia:en:44",
        ]
        assert requests_log[0].url.params["offset"] == "2"

        # query routes to /search endpoint.
        requests_log.clear()
        search_docs = list(source.stream("thalamus"))
        assert [doc.id for doc in search_docs] == ["huggingface:wikipedia:en:25"]
        assert len(requests_log) == 1
        assert requests_log[0].url.path == "/search"
        assert requests_log[0].url.params["query"] == "thalamus"

        # Empty search returns [] cleanly.
        requests_log.clear()
        assert list(source.stream("nonexistent_topic")) == []
        assert len(requests_log) == 1


def test_huggingface_splits_resolution_and_generic_dataset_streaming() -> None:
    """Resolves /splits lazily and yields base Document for generic custom datasets."""
    requests_log: list[httpx.Request] = []
    transport = _build_mock_transport(requests_log)

    with HuggingFaceSource(
        transport=transport,
        min_request_interval=0.0,
        page_size=2,
    ) as source:
        splits = source.list_splits("org/custom-notes")
        assert splits == [
            ("default", "train"),
            ("default", "validation"),
        ]

        # Generic custom dataset stream without explicit config/split uses /splits lazily.
        requests_log.clear()
        custom_iter = source.stream(dataset="org/custom-notes")
        assert len(requests_log) == 0

        docs = list(custom_iter)
        assert [req.url.path for req in requests_log] == ["/splits", "/rows", "/rows"]
        assert len(docs) == 3
        assert all(type(doc) is Document for doc in docs)
        assert docs[0].id == "huggingface:org/custom-notes:default:note-1"
        assert docs[0].title == "Distributed Systems Notes"
        assert docs[0].body == "Chapter 1: Consensus.\n\nChapter 2: Raft and Paxos."
        assert docs[0].pages is None
        assert docs[0].extra["dataset"] == "org/custom-notes"
        assert docs[0].extra["config"] == "default"
        assert docs[0].extra["split"] == "train"
        assert docs[0].extra["language"] == "en"

        # When both config and split are provided, /splits is not called.
        requests_log.clear()
        paged_docs = list(
            source.stream(
                dataset="org/custom-notes",
                config="default",
                split="train",
                paged=True,
                limit=1,
            )
        )
        assert [req.url.path for req in requests_log] == ["/rows"]
        assert len(paged_docs) == 1
        assert type(paged_docs[0]) is Document
        assert paged_docs[0].body is None
        assert paged_docs[0].pages == ["Chapter 1: Consensus.", "Chapter 2: Raft and Paxos."]

    # wikipedia_snapshot=None resolves latest snapshot config via /splits.
    requests_log.clear()
    multi_snapshot_splits = {
        WIKIPEDIA_DATASET: [
            {"dataset": WIKIPEDIA_DATASET, "config": "20231101.en", "split": "train"},
            {"dataset": WIKIPEDIA_DATASET, "config": "20240601.en", "split": "train"},
        ]
    }
    latest_rows = {
        (WIKIPEDIA_DATASET, "20240601.en", "train"): [WIKI_EN_ROWS[0]],
    }
    with HuggingFaceSource(
        wikipedia_snapshot=None,
        transport=_build_mock_transport(
            requests_log,
            datasets=latest_rows,
            splits_by_dataset=multi_snapshot_splits,
        ),
        min_request_interval=0.0,
    ) as auto_wiki:
        latest_docs = list(auto_wiki.stream(limit=1))
        assert [req.url.path for req in requests_log] == ["/splits", "/rows"]
        assert requests_log[1].url.params["config"] == "20240601.en"
        assert isinstance(latest_docs[0], WikipediaDocument)
        assert latest_docs[0].id == "huggingface:wikipedia:en:12"


def test_huggingface_wikipedia_field_mapping_and_paged_modes() -> None:
    """Maps WikipediaDocument fields accurately and enforces body/pages mutual exclusivity."""
    transport = _build_mock_transport()

    with HuggingFaceSource(transport=transport, min_request_interval=0.0, page_size=2) as source:
        unpaged = list(source.stream(paged=False))
        paged = list(source.stream(paged=True))

    assert len(unpaged) == 4
    assert len(paged) == 4
    assert all(isinstance(doc, WikipediaDocument) for doc in unpaged)

    first = unpaged[0]
    assert isinstance(first, WikipediaDocument)
    assert first.id == "huggingface:wikipedia:en:12"
    assert first.source_id == "12"
    assert first.title == "Anarchism"
    assert first.date == dt.datetime(2024, 1, 10, 9, 0, tzinfo=dt.UTC)
    assert first.url == "https://en.wikipedia.org/wiki/Anarchism"
    assert first.language == "en"
    assert first.page_id == 12
    assert first.revision_id == 7001
    assert first.body == "Anarchism is a political philosophy.\fIt opposes hierarchical authority."
    assert first.pages is None
    assert first.authors == []
    assert first.extra == {
        "dataset": WIKIPEDIA_DATASET,
        "config": f"{DEFAULT_WIKIPEDIA_SNAPSHOT}.en",
        "split": "train",
        "row_idx": 0,
    }

    first_paged = paged[0]
    assert isinstance(first_paged, WikipediaDocument)
    assert first_paged.body is None
    assert first_paged.pages == [
        "Anarchism is a political philosophy.",
        "It opposes hierarchical authority.",
    ]
    assert first_paged.id == first.id
    assert first_paged.page_id == first.page_id
    assert first_paged.revision_id == first.revision_id
    assert first_paged.extra == first.extra

    # Blank text leaves both body and pages None.
    assert unpaged[2].body is None
    assert unpaged[2].pages is None
    assert paged[2].body is None
    assert paged[2].pages is None

    # text_page_size further splits long article text into bounded pages.
    with HuggingFaceSource(
        transport=transport,
        min_request_interval=0.0,
        text_page_size=25,
    ) as chunked_source:
        chunked = list(chunked_source.stream("memory", paged=True))
    assert chunked[0].body is None
    assert chunked[0].pages is not None
    assert len(chunked[0].pages) >= 2
    assert all(len(p) <= 25 for p in chunked[0].pages)


def test_huggingface_since_language_limit_search_and_include_authors() -> None:
    """Enforces since, language, limit, search regex fallback, and include_authors."""
    requests_log: list[httpx.Request] = []
    undated_rows = [
        _hf_row(0, row_id="1", title="No Date 1", text="First undated article."),
        _hf_row(1, row_id="2", title="No Date 2", text="Second undated article."),
    ]
    datasets = {
        (WIKIPEDIA_DATASET, f"{DEFAULT_WIKIPEDIA_SNAPSHOT}.en", "train"): WIKI_EN_ROWS,
        (WIKIPEDIA_DATASET, f"{DEFAULT_WIKIPEDIA_SNAPSHOT}.fr", "train"): WIKI_FR_ROWS,
        ("org/custom-notes", "default", "train"): CUSTOM_BOOK_NOTES_ROWS,
        ("org/undated", "default", "train"): undated_rows,
    }
    features = {
        ("org/undated", "default", "train"): [
            {"feature_idx": 0, "name": "id"},
            {"feature_idx": 1, "name": "title"},
            {"feature_idx": 2, "name": "text"},
        ]
    }
    transport = _build_mock_transport(
        requests_log,
        datasets=datasets,
        features_by_key=features,
    )

    with HuggingFaceSource(transport=transport, min_request_interval=0.0, page_size=2) as source:
        # limit=0 yields nothing with zero HTTP calls.
        assert list(source.stream(limit=0)) == []
        assert len(requests_log) == 0

        # limit=1 requests length=1 and yields 1 doc.
        limited = list(source.stream(limit=1))
        assert [doc.id for doc in limited] == ["huggingface:wikipedia:en:12"]
        assert requests_log[0].url.params["length"] == "1"

        # since filters inclusively by row timestamp and respects limit.
        requests_log.clear()
        since_docs = list(source.stream(since="2024-01-12", limit=2))
        assert [doc.id for doc in since_docs] == [
            "huggingface:wikipedia:en:25",
            "huggingface:wikipedia:en:39",
        ]

        since_date_docs = list(source.stream(since=dt.date(2024, 1, 20)))
        assert [doc.id for doc in since_date_docs] == ["huggingface:wikipedia:en:44"]

        # Dataset without date metadata yields empty immediately after inspecting page 1.
        requests_log.clear()
        assert (
            list(
                source.stream(
                    dataset="org/undated",
                    config="default",
                    split="train",
                    since="2024-01-01",
                )
            )
            == []
        )
        assert len(requests_log) == 1

        # include_dates=False returns empty_stream without HTTP calls when since is set.
        requests_log.clear()
        assert list(source.stream(since="2024-01-01", include_dates=False)) == []
        assert len(requests_log) == 0

        # language selects language-specific Wikipedia config (e.g. 20231101.fr).
        requests_log.clear()
        fr_docs = list(source.stream(language=" FR "))
        assert len(fr_docs) == 1
        assert isinstance(fr_docs[0], WikipediaDocument)
        assert fr_docs[0].language == "fr"
        assert fr_docs[0].id == "huggingface:wikipedia:fr:201"
        assert requests_log[0].url.params["config"] == "20231101.fr"

        # language filters by language column on generic multi-language datasets.
        requests_log.clear()
        custom_en = list(
            source.stream(
                dataset="org/custom-notes",
                config="default",
                split="train",
                language="EN",
                limit=2,
            )
        )
        assert [doc.id for doc in custom_en] == [
            "huggingface:org/custom-notes:default:note-1",
            "huggingface:org/custom-notes:default:note-3",
        ]

        # Datasets without a language column ignore language filter and return all rows.
        undated_fr = list(
            source.stream(
                dataset="org/undated",
                config="default",
                split="train",
                language="fr",
            )
        )
        assert len(undated_fr) == 2

        # search filters case-insensitively across body and pages while respecting limit.
        for paged in (False, True):
            search_docs = list(
                source.stream(
                    paged=paged,
                    search=r"vertebrate\s+brain|initial\s+acquisition",
                    limit=1,
                )
            )
            assert [doc.id for doc in search_docs] == ["huggingface:wikipedia:en:25"]

        # Combined query + search narrows upstream via /search then applies regex filter.
        requests_log.clear()
        combo = list(source.stream("thalamus", search=r"vertebrate\s+brain"))
        assert [doc.id for doc in combo] == ["huggingface:wikipedia:en:25"]
        assert requests_log[0].url.path == "/search"

        # include_authors=False leaves [], include_authors=True extracts deduplicated authors.
        no_authors = list(source.stream())
        assert all(doc.authors == [] for doc in no_authors)

        with_authors = list(source.stream(include_authors=True))
        assert with_authors[0].authors == ["Alice Editor", "Bob Wiki"]
        assert with_authors[1].authors == ["Carol Neuro", "Bob Wiki"]
        assert with_authors[2].authors == []
        assert with_authors[3].authors == ["Dana Researcher"]


def test_huggingface_rate_limiting_and_429_5xx_backoff() -> None:
    """Enforces configurable RateLimiter delays, User-Agent, and 429/5xx backoff."""
    with HuggingFaceSource() as default_source:
        assert default_source._client._rate_limiter is not None
        assert default_source._client._rate_limiter.min_interval == pytest.approx(
            DEFAULT_MIN_REQUEST_INTERVAL
        )
        assert "korpus/" in default_source.user_agent

    clock_now = 50.0
    limiter_sleeps: list[float] = []

    def fake_clock() -> float:
        return clock_now

    def fake_sleep(seconds: float) -> None:
        nonlocal clock_now
        limiter_sleeps.append(seconds)
        clock_now += seconds

    requests_log: list[httpx.Request] = []
    transport = _build_mock_transport(requests_log)
    limiter = RateLimiter(min_interval=0.5, clock=fake_clock, sleep=fake_sleep)

    with HuggingFaceSource(
        transport=transport,
        rate_limiter=limiter,
        page_size=2,
        user_agent="korpus-hf-test/1.0",
        sleep=fake_sleep,
    ) as paced_source:
        docs = list(paced_source.stream())

    assert len(docs) == 4
    assert len(requests_log) == 2
    assert limiter_sleeps == [pytest.approx(0.5)]
    assert requests_log[0].headers["User-Agent"] == "korpus-hf-test/1.0"

    # Exponential backoff with Retry-After on HTTP 429 and HTTP 5xx.
    backoff_sleeps: list[float] = []
    attempt = 0

    def flaky_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            return httpx.Response(429, headers={"Retry-After": "1.25"})
        if attempt == 2:
            return httpx.Response(503)
        if attempt == 3:
            return httpx.Response(500)
        return httpx.Response(200, json={"rows": [WIKI_EN_ROWS[0]]})

    with HuggingFaceSource(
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
    assert backoff_sleeps == [1.25, 1.0, 2.0]

    # Exhausted 429 raises RateLimitError.
    def always_429(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "0.25"})

    with (
        HuggingFaceSource(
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


def test_huggingface_error_handling_validation_and_korpus_stream(tmp_path: Any) -> None:
    """Validates parameters, wraps API/HTTP errors, writes nothing to disk, and integrates."""
    with pytest.raises(ValueError, match="base_url"):
        HuggingFaceSource(base_url="   ")
    with pytest.raises(ValueError, match="page_size"):
        HuggingFaceSource(page_size=0)
    with pytest.raises(ValueError, match="page_size"):
        HuggingFaceSource(page_size=MAX_PAGE_SIZE + 1)
    with pytest.raises(ValueError, match="text_page_size"):
        HuggingFaceSource(text_page_size=0)
    with pytest.raises(ValueError, match="user_agent"):
        HuggingFaceSource(user_agent="   ")
    with pytest.raises(TypeError, match="user_agent must be"):
        HuggingFaceSource(user_agent=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at most one"):
        HuggingFaceSource(requests_per_second=1.0, min_request_interval=1.0)
    with pytest.raises(ValueError, match="blank"):
        HuggingFaceSource(language="   ")
    with pytest.raises(ValueError, match="blank"):
        HuggingFaceSource(dataset="   ")

    def error_handler(request: httpx.Request) -> httpx.Response:
        q = request.url.params.get("query", "")
        if q == "api_error":
            return httpx.Response(200, json={"error": "Dataset viewer disabled"})
        if q == "malformed":
            return httpx.Response(200, json={"rows": "not-a-list"})
        if q == "bad_entry":
            return httpx.Response(200, json={"rows": ["not-an-object"]})
        return httpx.Response(404)

    with HuggingFaceSource(
        transport=httpx.MockTransport(error_handler),
        min_request_interval=0.0,
    ) as source:
        with pytest.raises(SourceFetchError, match="Dataset viewer disabled"):
            list(source.stream("api_error"))
        with pytest.raises(SourceFetchError, match="rows"):
            list(source.stream("malformed"))
        with pytest.raises(SourceFetchError, match="row entry"):
            list(source.stream("bad_entry"))
        with pytest.raises(SourceNotFoundError) as not_found:
            list(source.stream("missing"))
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
        with pytest.raises(ValueError, match="offset"):
            source.stream(offset=-1)
        with pytest.raises(TypeError, match="Unexpected keyword"):
            source.stream(unknown_param=True)

    # Signature matches DataSource.stream unified parameters
    params = inspect.signature(HuggingFaceSource.stream).parameters
    assert "since" in params and params["since"].default is None
    assert "language" in params and params["language"].default is None
    assert "limit" in params and params["limit"].default is None
    assert "search" in params and params["search"].default is None
    assert "include_authors" in params and params["include_authors"].default is False

    # Top-level korpus.stream("huggingface", ...) works and writes nothing to disk.
    transport = _build_mock_transport()
    docs = list(
        korpus.stream(
            "huggingface",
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
    assert doc.id == "huggingface:wikipedia:en:25"
    assert doc.authors == ["Carol Neuro", "Bob Wiki"]
    assert doc.body is None
    assert doc.pages == ["The thalamus is a paired structure in the vertebrate brain."]
    assert list(tmp_path.iterdir()) == []
