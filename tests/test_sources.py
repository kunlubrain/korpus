"""Unit tests for the DataSource streaming interface and SourceRegistry."""

import datetime as dt
import inspect
from collections.abc import Iterator
from typing import Any

import pytest

import korpus
from korpus import (
    DataSource,
    Document,
    SourceRegistry,
    UnknownSourceError,
    default_registry,
    filter_documents_by_search,
    format_text,
    get_source,
    list_sources,
    register_source,
)
from korpus.base import DataSource as BaseDataSource
from korpus.registry import (
    SourceRegistry as RegistrySourceRegistry,
)
from korpus.registry import (
    UnknownSourceError as RegistryUnknownSourceError,
)


class NewsDocument(Document):
    """Custom heterogeneous document subclass representing a news article."""

    outlet: str


class PatentDocument(Document):
    """Custom heterogeneous document subclass representing a patent filing."""

    patent_number: str


class MockNewsSource(DataSource):
    """Mock heterogeneous news source supporting all unified stream parameters."""

    name = "news"

    def __init__(self, outlet: str = "Daily Wire") -> None:
        self.outlet = outlet
        self._records: list[dict[str, Any]] = [
            {
                "id": "news-1",
                "title": "AI Standards Released",
                "date": dt.date(2026, 1, 10),
                "language": "en",
                "authors": ["Alice Reporter"],
                "pages": ["AI Standards paragraph one.", "AI Standards paragraph two."],
                "url": "https://news.example.org/1",
                "topic": "tech",
            },
            {
                "id": "news-2",
                "title": "Climate Summit Report",
                "date": dt.date(2026, 1, 11),
                "language": "fr",
                "authors": ["Bob Correspondent", "Carol Editor"],
                "pages": ["Climate Summit summary page."],
                "url": "https://news.example.org/2",
                "topic": "policy",
            },
            {
                "id": "news-3",
                "title": "Metadata Only Notice",
                "date": dt.date(2026, 1, 12),
                "language": "en",
                "authors": [],
                "pages": None,
                "url": "https://news.example.org/3",
                "topic": "tech",
            },
        ]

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
        since_date = self.parse_since(since)
        normalized_language = self.normalize_language(language)
        topic = kwargs.pop("topic", None)
        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise TypeError(f"Unexpected keyword argument(s): {unknown}")

        def _iter_docs() -> Iterator[Document]:
            for record in self._records:
                if query is not None and query.lower() not in record["title"].lower():
                    continue
                if topic is not None and record["topic"] != topic:
                    continue
                if since_date is not None and record["date"] < since_date:
                    continue
                if normalized_language is not None and record["language"] != normalized_language:
                    continue

                text = format_text(pages=record["pages"], paged=paged)
                yield NewsDocument(
                    id=record["id"],
                    title=record["title"],
                    date=record["date"],
                    url=record["url"],
                    source_id=record["id"],
                    authors=list(record["authors"]) if include_authors else [],
                    outlet=self.outlet,
                    extra={"topic": record["topic"], "language": record["language"]},
                    **text.as_dict(),
                )

        return filter_documents_by_search(_iter_docs(), search, limit=limit)


def test_top_level_exports_match_canonical_modules() -> None:
    """Top-level korpus exports reference the canonical base and registry objects."""
    assert DataSource is BaseDataSource
    assert SourceRegistry is RegistrySourceRegistry
    assert UnknownSourceError is RegistryUnknownSourceError
    assert korpus.register_source is register_source
    assert korpus.get_source is get_source
    assert korpus.list_sources is list_sources


def test_data_source_cannot_be_instantiated_directly() -> None:
    """DataSource is abstract and enforces implementing stream()."""
    with pytest.raises(TypeError, match="abstract"):
        DataSource()  # type: ignore[abstract]

    class IncompleteSource(DataSource):
        pass

    with pytest.raises(TypeError, match="stream"):
        IncompleteSource()  # type: ignore[abstract]


def test_validate_limit_accepts_non_negative_and_rejects_negative() -> None:
    """validate_limit accepts None, zero, and positive integers, rejecting negatives."""
    DataSource.validate_limit(None)
    DataSource.validate_limit(0)
    DataSource.validate_limit(10)

    with pytest.raises(ValueError, match="non-negative"):
        DataSource.validate_limit(-1)


def test_parse_since_accepts_valid_dates_and_rejects_invalid_inputs() -> None:
    """parse_since validates strict YYYY-MM-DD strings and datetime.date values."""
    assert DataSource.parse_since(None) is None
    assert DataSource.parse_since("2024-03-15") == dt.date(2024, 3, 15)
    assert DataSource.parse_since(" 2024-02-29 ") == dt.date(2024, 2, 29)

    date_obj = dt.date(2025, 1, 20)
    assert DataSource.parse_since(date_obj) == date_obj

    dt_obj = dt.datetime(2025, 1, 20, 14, 30, tzinfo=dt.UTC)
    parsed_from_dt = DataSource.parse_since(dt_obj)
    assert type(parsed_from_dt) is dt.date
    assert parsed_from_dt == dt.date(2025, 1, 20)

    for invalid in (
        "",
        "   ",
        "20240315",
        "2024-3-15",
        "2024-W11-5",
        "2024-03-15T00:00:00Z",
        "not-a-date",
        "2023-02-29",
        "2024-13-01",
        "2024-04-31",
    ):
        with pytest.raises(ValueError):
            DataSource.parse_since(invalid)

    with pytest.raises(TypeError, match="since must be"):
        DataSource.parse_since(20240315)  # type: ignore[arg-type]


def test_normalize_language_accepts_codes_and_rejects_invalid_inputs() -> None:
    """normalize_language trims and lowercases language codes and rejects blanks."""
    assert DataSource.normalize_language(None) is None
    assert DataSource.normalize_language("en") == "en"
    assert DataSource.normalize_language("  EN ") == "en"
    assert DataSource.normalize_language("en-US") == "en-us"

    for blank in ("", "   "):
        with pytest.raises(ValueError, match="blank"):
            DataSource.normalize_language(blank)

    with pytest.raises(TypeError, match="language must be"):
        DataSource.normalize_language(123)  # type: ignore[arg-type]


def test_empty_stream_and_unsupported_since_fallback() -> None:
    """DataSource.empty_stream provides an empty-iterator fallback when since is unsupported."""
    empty_iter = DataSource.empty_stream()
    assert isinstance(empty_iter, Iterator)
    assert list(empty_iter) == []

    class NoDateFilterSource(DataSource):
        def __init__(self) -> None:
            self.fetched = 0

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
            if self.parse_since(since) is not None:
                return self.empty_stream()
            self.fetched += 1
            return iter([Document(id="no-date-1", title="No Date Filter Doc", body="Body text.")])

    source = NoDateFilterSource()
    assert [d.id for d in source.stream()] == ["no-date-1"]
    assert source.fetched == 1

    # Unsupported since yields nothing without fetching records.
    assert list(source.stream(since="2024-01-01")) == []
    assert list(source.stream(since=dt.date(2024, 1, 1))) == []
    assert source.fetched == 1

    # Invalid since still raises ValueError.
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        source.stream(since="not-a-date")


def test_stream_signatures_and_parameter_forwarding() -> None:
    """DataSource.stream and korpus.stream expose and forward unified parameters."""
    base_params = inspect.signature(DataSource.stream).parameters
    top_params = inspect.signature(korpus.stream).parameters
    for params in (base_params, top_params):
        assert "since" in params and params["since"].default is None
        assert "language" in params and params["language"].default is None
        assert "limit" in params and params["limit"].default is None
        assert "search" in params and params["search"].default is None
        assert "include_authors" in params and params["include_authors"].default is False

    calls: list[dict[str, Any]] = []

    class RecordingSource(DataSource):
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
            calls.append(
                {
                    "query": query,
                    "paged": paged,
                    "since": since,
                    "language": language,
                    "limit": limit,
                    "search": search,
                    "include_authors": include_authors,
                    "kwargs": kwargs,
                }
            )
            authors = ["Alice Researcher"] if include_authors else []
            yield Document(id="rec-1", title="Recorded Doc", authors=authors)

    registry = SourceRegistry()
    registry.register_source("recording", RecordingSource)

    default_docs = list(korpus.stream("recording", registry=registry))
    assert len(default_docs) == 1
    assert default_docs[0].authors == []
    assert calls[-1] == {
        "query": None,
        "paged": False,
        "since": None,
        "language": None,
        "limit": None,
        "search": None,
        "include_authors": False,
        "kwargs": {},
    }

    explicit_docs = list(
        korpus.stream(
            "recording",
            "neuroscience",
            paged=True,
            since="2024-01-01",
            language="en",
            limit=5,
            search="thalamus memory",
            include_authors=True,
            registry=registry,
            custom_opt="val",
        )
    )
    assert len(explicit_docs) == 1
    assert explicit_docs[0].authors == ["Alice Researcher"]
    assert calls[-1] == {
        "query": "neuroscience",
        "paged": True,
        "since": "2024-01-01",
        "language": "en",
        "limit": 5,
        "search": "thalamus memory",
        "include_authors": True,
        "kwargs": {"custom_opt": "val"},
    }

    date_obj = dt.date(2025, 2, 1)
    list(korpus.stream("recording", since=date_obj, registry=registry))
    assert calls[-1]["since"] == date_obj

    legacy_calls: list[dict[str, Any]] = []

    class LegacyKwargsSource(DataSource):
        def stream(
            self,
            query: str | None = None,
            *,
            paged: bool = False,
            limit: int | None = None,
            **kwargs: Any,
        ) -> Iterator[Document]:
            legacy_calls.append({"query": query, "paged": paged, "limit": limit, "kwargs": kwargs})
            yield Document(id="legacy-1", title="Legacy Doc")

    registry.register_source("legacy", LegacyKwargsSource)
    list(
        korpus.stream(
            "legacy",
            since="2024-05-01",
            language="en",
            limit=3,
            search="memory",
            include_authors=True,
            registry=registry,
        )
    )
    assert legacy_calls[-1] == {
        "query": None,
        "paged": False,
        "limit": 3,
        "kwargs": {
            "since": "2024-05-01",
            "language": "en",
            "search": "memory",
            "include_authors": True,
        },
    }


def test_register_list_resolve_and_stream_mock_source_paged_and_unpaged() -> None:
    """A custom mock source registers cleanly and honors paged=False and paged=True."""
    registry = SourceRegistry()
    returned = registry.register_source("news", MockNewsSource)

    assert returned is MockNewsSource
    assert registry.list_sources() == ["news"]
    assert "news" in registry
    assert len(registry) == 1

    source = registry.get_source("news", outlet="Global Gazette")
    assert isinstance(source, MockNewsSource)
    assert source.outlet == "Global Gazette"

    # Unpaged stream (default): body populated when text exists, pages=None.
    unpaged_iter = source.stream()
    assert isinstance(unpaged_iter, Iterator)
    unpaged_docs = list(unpaged_iter)
    assert len(unpaged_docs) == 3
    assert all(isinstance(doc, NewsDocument) for doc in unpaged_docs)
    assert unpaged_docs[0].body == "AI Standards paragraph one.\n\nAI Standards paragraph two."
    assert unpaged_docs[0].pages is None
    assert unpaged_docs[1].body == "Climate Summit summary page."
    assert unpaged_docs[1].pages is None
    # Document with no available text leaves both body and pages as None.
    assert unpaged_docs[2].body is None
    assert unpaged_docs[2].pages is None

    # Paged stream: pages populated as list[str] when text exists, body=None.
    paged_docs = list(source.stream(paged=True))
    assert len(paged_docs) == 3
    assert paged_docs[0].body is None
    assert paged_docs[0].pages == [
        "AI Standards paragraph one.",
        "AI Standards paragraph two.",
    ]
    assert paged_docs[1].body is None
    assert paged_docs[1].pages == ["Climate Summit summary page."]
    assert paged_docs[2].body is None
    assert paged_docs[2].pages is None


def test_stream_query_limit_and_kwargs_filtering() -> None:
    """Mock source respects query, limit, kwargs, and lazy iterator consumption."""
    registry = SourceRegistry()
    registry.register_source("news", MockNewsSource)
    source = registry.get_source("news")

    assert list(source.stream(limit=0)) == []

    tech_docs = list(source.stream(topic="tech", limit=1, paged=True))
    assert len(tech_docs) == 1
    assert tech_docs[0].id == "news-1"
    assert tech_docs[0].pages == ["AI Standards paragraph one.", "AI Standards paragraph two."]

    queried_docs = list(source.stream(query="climate"))
    assert [doc.id for doc in queried_docs] == ["news-2"]

    with pytest.raises(ValueError, match="non-negative"):
        list(source.stream(limit=-5))


def test_heterogeneous_sources_plug_in_uniformly_via_decorator_and_factory() -> None:
    """Multiple heterogeneous sources stream through the exact same interface."""
    registry = SourceRegistry()
    registry.register_source("news", MockNewsSource)

    @registry.register_source("patent")
    class MockPatentSource(DataSource):
        def __init__(self, jurisdiction: str = "US") -> None:
            self.jurisdiction = jurisdiction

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
            claims = ["Claim 1: Apparatus.", "Claim 2: Method."]
            docs = [
                PatentDocument(
                    id="pat-1",
                    title="Quantum Widget",
                    body=None if paged else "\n".join(claims),
                    pages=claims if paged else None,
                    authors=["Ada Inventor"] if include_authors else [],
                    patent_number=f"{self.jurisdiction}999999B1",
                )
            ]
            matching = (
                doc
                for doc in docs
                if query is None or query.lower() in doc.title.lower()
            )
            return filter_documents_by_search(matching, search, limit=limit)

    assert registry.list_sources() == ["news", "patent"]

    sources: list[DataSource] = [
        registry.get_source("news"),
        registry.get_source("patent", jurisdiction="EP"),
    ]
    all_docs: list[Document] = [doc for src in sources for doc in src.stream(paged=True, limit=1)]

    assert len(all_docs) == 2
    assert isinstance(all_docs[0], NewsDocument)
    assert isinstance(all_docs[1], PatentDocument)
    assert all_docs[1].patent_number == "EP999999B1"
    assert all_docs[1].body is None
    assert all_docs[1].pages == ["Claim 1: Apparatus.", "Claim 2: Method."]


def test_registry_supports_callable_factory_and_validates_return_type() -> None:
    """SourceRegistry supports callable factories and validates returned instances."""
    registry = SourceRegistry()
    registry.register_source("news_factory", lambda prefix="Reuters": MockNewsSource(outlet=prefix))

    source = registry.get_source("news_factory", prefix="AP")
    assert isinstance(source, MockNewsSource)
    assert source.outlet == "AP"

    registry.register_source("bad_factory", lambda: "not a source")  # type: ignore[type-var]
    with pytest.raises(TypeError, match="expected a DataSource instance"):
        registry.get_source("bad_factory")


def test_registry_unknown_source_error_is_clear() -> None:
    """Resolving an unknown source raises UnknownSourceError with helpful context."""
    empty_registry = SourceRegistry()
    with pytest.raises(UnknownSourceError) as empty_exc_info:
        empty_registry.get_source("arxiv")

    assert isinstance(empty_exc_info.value, KeyError)
    assert "arxiv" in str(empty_exc_info.value)
    assert "No sources are currently registered" in str(empty_exc_info.value)

    populated_registry = SourceRegistry()
    populated_registry.register_source("news", MockNewsSource)
    with pytest.raises(UnknownSourceError) as pop_exc_info:
        populated_registry.get_source("openalex")

    assert "openalex" in str(pop_exc_info.value)
    assert "news" in str(pop_exc_info.value)


def test_registry_validation_duplicates_overwrite_and_removal() -> None:
    """Registry validates inputs, guards against duplicates, and supports removal."""
    registry = SourceRegistry()

    with pytest.raises(ValueError, match="non-empty"):
        registry.register_source("   ", MockNewsSource)

    with pytest.raises(TypeError, match="must be a str"):
        registry.register_source(123, MockNewsSource)  # type: ignore[call-overload]

    with pytest.raises(TypeError, match="must subclass DataSource"):
        registry.register_source("not_source", Document)  # type: ignore[type-var]

    with pytest.raises(TypeError, match="abstract"):
        registry.register_source("abstract_base", DataSource)

    with pytest.raises(TypeError, match="DataSource subclass or callable factory"):
        registry.register_source("bad_obj", "not_callable")  # type: ignore[call-overload]

    registry.register_source("news", MockNewsSource)
    with pytest.raises(ValueError, match="already registered"):
        registry.register_source("news", MockNewsSource)

    # Overwrite replaces the existing registration cleanly.
    registry.register_source(
        "news",
        lambda: MockNewsSource(outlet="Overwritten"),
        overwrite=True,
    )
    overwritten_source = registry.get_source("news")
    assert isinstance(overwritten_source, MockNewsSource)
    assert overwritten_source.outlet == "Overwritten"

    registry.unregister_source("news")
    assert "news" not in registry
    assert registry.list_sources() == []

    with pytest.raises(UnknownSourceError, match="news"):
        registry.unregister_source("news")

    registry.register_source("news", MockNewsSource)
    registry.clear()
    assert len(registry) == 0


def test_module_level_default_registry_helpers() -> None:
    """Top-level register_source, get_source, and list_sources delegate to default_registry."""
    source_name = "_test_mock_news"
    try:
        register_source(source_name, MockNewsSource, overwrite=True)
        assert source_name in list_sources()

        source = get_source(source_name, outlet="Default Registry News")
        docs = list(source.stream(limit=1))
        assert len(docs) == 1
        assert isinstance(docs[0], NewsDocument)
        assert docs[0].outlet == "Default Registry News"
    finally:
        if source_name in default_registry:
            default_registry.unregister_source(source_name)


@pytest.mark.parametrize("paged", [False, True])
def test_mock_news_source_supports_extended_stream_parameters(paged: bool) -> None:
    """MockNewsSource enforces all extended stream parameters via korpus.stream."""
    registry = SourceRegistry()
    registry.register_source("news", MockNewsSource)

    # limit=None yields all records.
    all_docs = list(korpus.stream("news", paged=paged, limit=None, registry=registry))
    assert [doc.id for doc in all_docs] == ["news-1", "news-2", "news-3"]
    assert all(doc.authors == [] for doc in all_docs)

    # limit=N caps yielded results.
    capped_docs = list(korpus.stream("news", paged=paged, limit=2, registry=registry))
    assert [doc.id for doc in capped_docs] == ["news-1", "news-2"]

    # since filters inclusively by date.
    since_docs = list(korpus.stream("news", paged=paged, since="2026-01-11", registry=registry))
    assert [doc.id for doc in since_docs] == ["news-2", "news-3"]

    # language filters normalized ISO codes.
    fr_docs = list(korpus.stream("news", paged=paged, language=" FR ", registry=registry))
    assert [doc.id for doc in fr_docs] == ["news-2"]

    # search filters via case-insensitive re.search over body (paged=False) and pages (paged=True).
    searched_docs = list(
        korpus.stream(
            "news",
            paged=paged,
            search=r"paragraph\s+two",
            include_authors=True,
            registry=registry,
        )
    )
    assert [doc.id for doc in searched_docs] == ["news-1"]
    assert searched_docs[0].authors == ["Alice Reporter"]

    # include_authors=True populates authors when available and leaves [] when unavailable.
    with_authors = list(korpus.stream("news", paged=paged, include_authors=True, registry=registry))
    assert with_authors[0].authors == ["Alice Reporter"]
    assert with_authors[1].authors == ["Bob Correspondent", "Carol Editor"]
    assert with_authors[2].authors == []


@pytest.mark.parametrize("paged", [False, True])
def test_custom_source_fallback_semantics_via_korpus_stream(paged: bool) -> None:
    """Custom sources handle since, language, search, and authors fallbacks uniformly."""
    registry = SourceRegistry()

    @registry.register_source("archive")
    class ArchiveFallbackSource(DataSource):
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

            docs = [
                Document(
                    id="arch-1",
                    title="First Entry",
                    authors=["Archive Author"] if include_authors else [],
                    **format_text(
                        pages=["Page A.", "Thalamus Memory notes."],
                        paged=paged,
                    ).as_dict(),
                ),
                Document(
                    id="arch-2",
                    title="Second Entry",
                    authors=[],
                    **format_text(pages=["Unrelated page."], paged=paged).as_dict(),
                ),
            ]
            return filter_documents_by_search(docs, search, limit=limit)

    # Unsupported since returns [].
    assert list(korpus.stream("archive", paged=paged, since="2026-01-01", registry=registry)) == []

    # Unsupported language is ignored and returns all documents.
    lang_docs = list(korpus.stream("archive", paged=paged, language="ja", registry=registry))
    assert [doc.id for doc in lang_docs] == ["arch-1", "arch-2"]
    assert all(doc.authors == [] for doc in lang_docs)

    # Client-side re.search over body/pages + include_authors fallback for missing authors.
    matches = list(
        korpus.stream(
            "archive",
            paged=paged,
            search=r"thalamus\s+memory",
            include_authors=True,
            limit=1,
            registry=registry,
        )
    )
    assert [doc.id for doc in matches] == ["arch-1"]
    assert matches[0].authors == ["Archive Author"]

    no_author_docs = list(
        korpus.stream("archive", paged=paged, include_authors=True, registry=registry)
    )
    assert no_author_docs[1].authors == []
