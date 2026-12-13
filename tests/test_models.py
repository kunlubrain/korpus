"""Unit tests for core Document data models and validation rules."""

import datetime as dt

import pytest
from pydantic import ValidationError

import korpus
import korpus.models as korpus_models
from korpus import (
    BookDocument,
    Document,
    ScientificPaperDocument,
    WikipediaDocument,
)
from korpus.models import (
    BookDocument as ModelsBookDocument,
)
from korpus.models import (
    Document as ModelsDocument,
)
from korpus.models import (
    ScientificPaperDocument as ModelsScientificPaperDocument,
)
from korpus.models import (
    WikipediaDocument as ModelsWikipediaDocument,
)


def test_top_level_exports_match_models_module() -> None:
    """Top-level korpus exports reference the canonical model classes."""
    assert Document is ModelsDocument
    assert ScientificPaperDocument is ModelsScientificPaperDocument
    assert WikipediaDocument is ModelsWikipediaDocument
    assert BookDocument is ModelsBookDocument
    assert {"Document", "ScientificPaperDocument", "WikipediaDocument", "BookDocument"}.issubset(
        set(korpus_models.__all__)
    )
    assert {"Document", "ScientificPaperDocument", "WikipediaDocument", "BookDocument"}.issubset(
        set(korpus.__all__)
    )


def test_document_minimal_defaults() -> None:
    """Document requires id and title and sets clean defaults for optional fields."""
    doc = Document(id="doc-1", title="Sample Title")

    assert doc.id == "doc-1"
    assert doc.title == "Sample Title"
    assert doc.date is None
    assert doc.body is None
    assert doc.pages is None
    assert doc.url is None
    assert doc.source_id is None
    assert doc.authors == []
    assert doc.extra == {}


def test_document_authors_and_extra_defaults_are_not_shared() -> None:
    """Each Document instance receives independent authors and extra defaults."""
    first = Document(id="1", title="First")
    second = Document(id="2", title="Second")
    first.authors.append("Alice Researcher")
    first.extra["tag"] = "a"

    assert second.authors == []
    assert second.extra == {}


def test_document_authors_acceptance_and_validation() -> None:
    """Document accepts list[str] for authors and rejects invalid types."""
    doc = Document(
        id="doc-auth",
        title="Authored Document",
        authors=["Alice Researcher", "Bob Scientist"],
    )
    assert doc.authors == ["Alice Researcher", "Bob Scientist"]

    with pytest.raises(ValidationError):
        Document(id="bad-auth-1", title="Bad", authors="Alice")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        Document(id="bad-auth-2", title="Bad", authors=None)  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        doc.authors = None  # type: ignore[assignment]


def test_document_with_body_and_optional_fields() -> None:
    """Document accepts body text along with url, source_id, and extra metadata."""
    pub_date = dt.date(2025, 3, 15)
    doc = Document(
        id="doc-2",
        title="Full Body Document",
        date=pub_date,
        body="Full text content.",
        url="https://example.org/doc-2",
        source_id="src-2",
        extra={"language": "en", "word_count": 3},
    )

    assert doc.date == pub_date
    assert doc.body == "Full text content."
    assert doc.pages is None
    assert doc.url == "https://example.org/doc-2"
    assert doc.source_id == "src-2"
    assert doc.extra == {"language": "en", "word_count": 3}


def test_document_with_pages() -> None:
    """Document accepts pages list when body is omitted."""
    doc = Document(
        id="doc-3",
        title="Paged Document",
        pages=["Page 1 text", "Page 2 text"],
    )

    assert doc.body is None
    assert doc.pages == ["Page 1 text", "Page 2 text"]


@pytest.mark.parametrize(
    ("raw_date", "expected_type", "expected_value"),
    [
        (dt.date(2024, 1, 10), dt.date, dt.date(2024, 1, 10)),
        (
            dt.datetime(2024, 1, 10, 14, 30, tzinfo=dt.UTC),
            dt.datetime,
            dt.datetime(2024, 1, 10, 14, 30, tzinfo=dt.UTC),
        ),
        ("2024-01-10", dt.date, dt.date(2024, 1, 10)),
        (
            "2024-01-10T14:30:00Z",
            dt.datetime,
            dt.datetime(2024, 1, 10, 14, 30, tzinfo=dt.UTC),
        ),
    ],
)
def test_document_date_handling(
    raw_date: dt.date | dt.datetime | str,
    expected_type: type[dt.date],
    expected_value: dt.date | dt.datetime,
) -> None:
    """Document accepts both date and datetime objects as well as ISO strings."""
    doc = Document(id="doc-date", title="Dated Doc", date=raw_date)  # type: ignore[arg-type]

    assert type(doc.date) is expected_type
    assert doc.date == expected_value


def test_document_invalid_date_raises_validation_error() -> None:
    """Invalid date strings are rejected with a ValidationError."""
    with pytest.raises(ValidationError):
        Document(id="doc-bad-date", title="Bad Date", date="not-a-date")  # type: ignore[arg-type]


def test_document_missing_required_fields_raises_validation_error() -> None:
    """Missing id or title fails validation."""
    with pytest.raises(ValidationError):
        Document(title="Missing ID")  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        Document(id="missing-title")  # type: ignore[call-arg]


def test_document_invalid_pages_type_raises_validation_error() -> None:
    """Passing a non-list value for pages fails validation."""
    with pytest.raises(ValidationError):
        Document(id="bad-pages", title="Bad Pages", pages="single string")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("body", "pages"),
    [
        ("Some text", ["Page 1"]),
        ("", []),
        ("", ["Page 1"]),
        ("Some text", []),
    ],
)
def test_document_body_and_pages_mutually_exclusive_on_init(
    body: str,
    pages: list[str],
) -> None:
    """Providing both body and pages at construction raises ValidationError."""
    with pytest.raises(ValidationError, match="mutually exclusive"):
        Document(id="conflict", title="Conflict", body=body, pages=pages)


def test_document_body_and_pages_mutually_exclusive_on_assignment() -> None:
    """Mutating a document to have both body and pages raises ValidationError."""
    doc_with_body = Document(id="b1", title="Body First", body="Hello")
    with pytest.raises(ValidationError, match="mutually exclusive"):
        doc_with_body.pages = ["Page 1"]

    doc_with_pages = Document(id="p1", title="Pages First", pages=["Page 1"])
    with pytest.raises(ValidationError, match="mutually exclusive"):
        doc_with_pages.body = "Hello"


def test_document_can_switch_between_body_and_pages_after_clearing() -> None:
    """Clearing body allows setting pages, and vice versa."""
    doc = Document(id="switch", title="Switchable", body="Initial body")
    doc.body = None
    doc.pages = ["Page 1", "Page 2"]
    assert doc.body is None
    assert doc.pages == ["Page 1", "Page 2"]

    doc.pages = None
    doc.body = "Restored body"
    assert doc.body == "Restored body"
    assert doc.pages is None


def test_scientific_paper_document_fields_and_inheritance() -> None:
    """ScientificPaperDocument extends Document with doi while preserving contract."""
    paper = ScientificPaperDocument(
        id="arxiv:2401.00001",
        title="Attention Is Still All You Need",
        date=dt.date(2024, 1, 1),
        body="Abstract text.",
        url="https://arxiv.org/abs/2401.00001",
        source_id="2401.00001",
        doi="10.48550/arXiv.2401.00001",
        extra={"categories": ["cs.CL"]},
    )

    assert isinstance(paper, Document)
    assert paper.doi == "10.48550/arXiv.2401.00001"
    assert paper.source_id == "2401.00001"
    assert paper.extra == {"categories": ["cs.CL"]}

    paper_without_doi = ScientificPaperDocument(id="oa:W1", title="No DOI Paper")
    assert paper_without_doi.doi is None


def test_scientific_paper_document_enforces_mutual_exclusivity() -> None:
    """ScientificPaperDocument inherits body/pages mutual exclusivity validation."""
    with pytest.raises(ValidationError, match="mutually exclusive"):
        ScientificPaperDocument(
            id="paper-conflict",
            title="Conflicting Paper",
            body="Abstract",
            pages=["Page 1"],
            doi="10.1000/test",
        )

    paper = ScientificPaperDocument(id="paper-ok", title="OK Paper", pages=["Page 1"])
    with pytest.raises(ValidationError, match="mutually exclusive"):
        paper.body = "Abstract"


def test_custom_heterogeneous_document_subclasses() -> None:
    """Future domain models can subclass Document without breaking the base contract."""

    class NewsDocument(Document):
        outlet: str
        section: str | None = None

    class PatentDocument(Document):
        patent_number: str
        jurisdiction: str = "US"

    news = NewsDocument(
        id="news-1",
        title="Breaking News",
        date=dt.datetime(2026, 2, 1, 9, 0, tzinfo=dt.UTC),
        body="News article body.",
        source_id="reuters-1",
        outlet="Reuters",
        section="Technology",
    )
    patent = PatentDocument(
        id="patent-1",
        title="Widget Apparatus",
        pages=["Claim 1", "Claim 2"],
        source_id="US1234567B2",
        patent_number="US1234567B2",
    )

    corpus: list[Document] = [news, patent]
    assert all(isinstance(item, Document) for item in corpus)
    assert news.outlet == "Reuters"
    assert patent.jurisdiction == "US"

    with pytest.raises(ValidationError, match="mutually exclusive"):
        PatentDocument(
            id="patent-bad",
            title="Bad Patent",
            body="Text",
            pages=["Page 1"],
            patent_number="US0000000A1",
        )


def test_document_json_round_trip() -> None:
    """Document and ScientificPaperDocument serialize and deserialize cleanly."""
    paper = ScientificPaperDocument(
        id="oa:W42",
        title="Serialized Paper",
        date=dt.date(2023, 11, 20),
        pages=["Page 1"],
        url="https://openalex.org/W42",
        source_id="W42",
        authors=["Alice Researcher", "Bob Scientist"],
        doi="10.1234/example",
        extra={"cited_by_count": 5},
    )

    payload = paper.model_dump_json()
    restored = ScientificPaperDocument.model_validate_json(payload)

    assert restored == paper
    assert restored.date == dt.date(2023, 11, 20)
    assert restored.pages == ["Page 1"]
    assert restored.authors == ["Alice Researcher", "Bob Scientist"]
    assert restored.doi == "10.1234/example"
    assert restored.extra == {"cited_by_count": 5}


def test_wikipedia_document_defaults_and_optional_fields() -> None:
    """WikipediaDocument extends Document with Wikipedia metadata and clean defaults."""
    minimal = WikipediaDocument(id="wiki:1", title="Python (programming language)")

    assert isinstance(minimal, Document)
    assert minimal.language is None
    assert minimal.page_id is None
    assert minimal.revision_id is None
    assert minimal.authors == []
    assert minimal.extra == {}
    assert minimal.body is None
    assert minimal.pages is None

    article = WikipediaDocument(
        id="wiki:23862",
        title="Python (programming language)",
        date=dt.datetime(2026, 1, 15, 12, 30, tzinfo=dt.UTC),
        body="Python is a high-level programming language.",
        url="https://en.wikipedia.org/wiki/Python_(programming_language)",
        source_id="23862",
        language="en",
        page_id=23862,
        revision_id=123456789,
        extra={"namespace": 0},
    )

    assert isinstance(article, Document)
    assert article.language == "en"
    assert article.page_id == 23862
    assert article.revision_id == 123456789
    assert article.body == "Python is a high-level programming language."
    assert article.extra == {"namespace": 0}


def test_wikipedia_document_validation_and_isolation() -> None:
    """WikipediaDocument isolates defaults and enforces validation on init and assignment."""
    first = WikipediaDocument(id="wiki:1", title="First Article")
    second = WikipediaDocument(id="wiki:2", title="Second Article")
    first.authors.append("Editor One")
    assert second.authors == []

    with pytest.raises(ValidationError):
        WikipediaDocument(
            id="wiki:bad-id",
            title="Bad Page ID",
            page_id="not-an-int",  # type: ignore[arg-type]
        )

    with pytest.raises(ValidationError):
        first.language = 123  # type: ignore[assignment]

    with pytest.raises(ValidationError):
        first.revision_id = "bad-rev"  # type: ignore[assignment]

    with pytest.raises(ValidationError, match="mutually exclusive"):
        WikipediaDocument(
            id="wiki:conflict",
            title="Conflicting Article",
            body="Article text",
            pages=["Section 1"],
        )

    paged = WikipediaDocument(id="wiki:paged", title="Paged Article", pages=["Page 1"])
    with pytest.raises(ValidationError, match="mutually exclusive"):
        paged.body = "Article text"


def test_book_document_defaults_and_optional_fields() -> None:
    """BookDocument extends Document with book metadata and clean defaults."""
    minimal = BookDocument(id="book:1", title="Untitled Book")

    assert isinstance(minimal, Document)
    assert minimal.language is None
    assert minimal.isbn is None
    assert minimal.publisher is None
    assert minimal.dataset is None
    assert minimal.authors == []
    assert minimal.extra == {}
    assert minimal.body is None
    assert minimal.pages is None

    book = BookDocument(
        id="book:k-and-r",
        title="The C Programming Language",
        date=dt.date(1988, 3, 22),
        pages=["Preface", "Chapter 1: A Tutorial Introduction"],
        url="https://example.org/books/k-and-r",
        source_id="k-and-r-2ed",
        authors=["Brian W. Kernighan", "Dennis M. Ritchie"],
        language="en",
        isbn="978-0-13-110362-7",
        publisher="Prentice Hall",
        dataset="HuggingFaceFW/finepdfs",
        extra={"edition": 2},
    )

    assert isinstance(book, Document)
    assert book.language == "en"
    assert book.isbn == "978-0-13-110362-7"
    assert book.publisher == "Prentice Hall"
    assert book.dataset == "HuggingFaceFW/finepdfs"
    assert book.authors == ["Brian W. Kernighan", "Dennis M. Ritchie"]
    assert book.pages == ["Preface", "Chapter 1: A Tutorial Introduction"]
    assert book.extra == {"edition": 2}


def test_book_document_validation_and_isolation() -> None:
    """BookDocument isolates defaults and enforces validation on init and assignment."""
    first = BookDocument(id="book:1", title="First Book")
    second = BookDocument(id="book:2", title="Second Book")
    first.authors.append("Author One")
    assert second.authors == []

    with pytest.raises(ValidationError):
        BookDocument(
            id="book:bad-isbn",
            title="Bad ISBN",
            isbn=1234567890,  # type: ignore[arg-type]
        )

    with pytest.raises(ValidationError):
        first.publisher = 42  # type: ignore[assignment]

    with pytest.raises(ValidationError):
        first.dataset = ["finepdfs"]  # type: ignore[assignment]

    with pytest.raises(ValidationError, match="mutually exclusive"):
        BookDocument(
            id="book:conflict",
            title="Conflicting Book",
            body="Full text",
            pages=["Page 1"],
        )

    body_book = BookDocument(id="book:body", title="Body Book", body="Full text")
    with pytest.raises(ValidationError, match="mutually exclusive"):
        body_book.pages = ["Page 1"]


def test_wikipedia_and_book_json_round_trip() -> None:
    """WikipediaDocument and BookDocument serialize and deserialize cleanly."""
    wiki = WikipediaDocument(
        id="wiki:42",
        title="Answer",
        body="42",
        language="en",
        page_id=42,
        revision_id=100,
    )
    assert WikipediaDocument.model_validate_json(wiki.model_dump_json()) == wiki

    book = BookDocument(
        id="book:42",
        title="Sample Book",
        pages=["Page 1", "Page 2"],
        authors=["Alice Author"],
        language="en",
        isbn="978-0-00-000000-0",
        publisher="Public Domain Press",
        dataset="common-corpus",
    )
    assert BookDocument.model_validate_json(book.model_dump_json()) == book
