# korpus

A Python corpus library for streaming documents from heterogeneous data sources (such as arXiv and OpenAlex) behind one uniform, typed interface.

## Installation

Requires Python 3.11 or newer.

```bash
pip install korpus
```

If you plan to use built-in PDF text extraction (`text_mode="pdf"` without a custom `pdf_extractor` callable), also install `pypdf`:

```bash
pip install pypdf
```

## Quickstart

Discover registered sources and stream documents directly from the top-level `korpus` package using `korpus.stream(...)` or `korpus.get_source(...)`.

```python
import korpus

# List built-in and custom registered sources
print(korpus.list_sources())  # ['arxiv', 'openalex']
```

### Streaming arXiv (`paged=False` and `paged=True`)

By default (`paged=False`), documents populate `body` as a single string and leave `pages=None`:

```python
import korpus

for doc in korpus.stream("arxiv", "attention", limit=5):
    print(doc.id, doc.title)
    print(doc.source_id, doc.doi)
    print(doc.body)   # str | None
    assert doc.pages is None
```

Pass `paged=True` to receive text split into `pages` (`list[str] | None`) with `body=None`:

```python
for doc in korpus.stream("arxiv", "cat:cs.CL", paged=True, limit=5):
    print(doc.id, doc.title)
    print(doc.pages)  # list[str] | None
    assert doc.body is None
```

You can also pass arXiv-specific query options (`sort_by`, `sort_order`, `id_list`, `text_mode`, etc.) directly to `stream(...)` or instantiate `ArxivSource` / `get_source("arxiv")` as a context manager:

```python
with korpus.get_source("arxiv", page_size=50) as arxiv:
    for doc in arxiv.stream("ti:transformers", sort_by="submittedDate", limit=10):
        print(doc.id, doc.extra.get("authors"))
```

### Streaming OpenAlex (`paged=False` and `paged=True`)

Pass source constructor options (such as `mailto` for OpenAlex's polite pool or `api_key`) via `source_kwargs` in `korpus.stream(...)`, or instantiate the source via `korpus.get_source(...)`:

```python
import korpus

# Unpaged mode (paged=False, default): doc.body is populated, doc.pages is None
for doc in korpus.stream(
    "openalex",
    "large language models",
    limit=5,
    source_kwargs={"mailto": "you@example.org"},
    filter="publication_year:2024",
    sort="cited_by_count:desc",
):
    print(doc.id, doc.title, doc.doi)
    print(doc.body)

# Paged mode (paged=True): doc.pages is populated, doc.body is None
with korpus.get_source("openalex", mailto="you@example.org") as openalex:
    for doc in openalex.stream("corpus linguistics", paged=True, limit=5):
        print(doc.id, doc.pages)
```

## Document Schema Reference

All sources yield Pydantic v2 `korpus.Document` instances (or domain-specific subclasses such as `korpus.ScientificPaperDocument`).

### Common `Document` Fields

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `id` | `str` | required | Unique document identifier (e.g. `"arxiv:2401.00001v1"`, `"openalex:W2741809807"`). |
| `title` | `str` | required | Document title. |
| `date` | `datetime.date \| datetime.datetime \| None` | `None` | Publication or release date/timestamp, if available. |
| `body` | `str \| None` | `None` | Full or summary text as a single string when `paged=False`. |
| `pages` | `list[str] \| None` | `None` | Text split into page strings when `paged=True`. |
| `url` | `str \| None` | `None` | Canonical web URL for the document, if available. |
| `source_id` | `str \| None` | `None` | Native identifier in the upstream source (e.g. `"2401.00001v1"` or `"W2741809807"`). |
| `extra` | `dict[str, Any]` | `{}` | Arbitrary source-specific metadata (e.g. `authors`, `categories`, `pdf_url`, `cited_by_count`, `venue`). |

### Mutual Exclusivity of `body` and `pages`

`Document` enforces mutual exclusivity between `body` and `pages` at construction and assignment time (`validate_assignment=True`):

- `paged=False` (default): `body` is populated (when text is available) and `pages` is `None`.
- `paged=True`: `pages` is populated as `list[str]` (when text is available) and `body` is `None`.
- Metadata-only records (no text available): both `body` and `pages` are `None`.
- Passing or assigning both `body` and `pages` as non-`None` raises a `ValueError`.

### Domain-Specific Subclasses (`ScientificPaperDocument`)

Built-in academic connectors (`arxiv` and `openalex`) yield `ScientificPaperDocument`, which extends `Document` with:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `doi` | `str \| None` | `None` | Normalized Digital Object Identifier (DOI), when available. |

Custom sources can either yield `Document` directly with metadata in `extra` or define their own `Document` subclass for typed domain fields.

## Implementing and Registering a Custom Source

To add a new heterogeneous data source (such as `"news"` or `"patent"`):

1. **(Optional)** Subclass `korpus.Document` to add typed domain fields.
2. Subclass `korpus.DataSource` and implement `stream(self, query=None, *, paged=False, limit=None, **kwargs)`.
3. Call `self.validate_limit(limit)` and use `korpus.format_text(..., paged=paged)` so `paged=False` and `paged=True` behave identically to built-in sources.
4. Register the source with `@korpus.register_source("<name>")` (or `korpus.register_source("<name>", MySource)`).

```python
from collections.abc import Iterator
import datetime as dt
from typing import Any

import korpus


class NewsDocument(korpus.Document):
    """Typed document schema for news articles."""

    outlet: str


@korpus.register_source("news")
class NewsSource(korpus.DataSource):
    """Custom heterogeneous source for news articles."""

    name = "news"

    def __init__(self, *, outlet: str = "Daily Wire") -> None:
        self.outlet = outlet
        self._articles = [
            {
                "id": "news-1",
                "title": "Open Corpora Standards Published",
                "date": dt.date(2026, 1, 10),
                "pages": ["Lead paragraph.", "Second paragraph."],
                "url": "https://news.example.org/news-1",
            },
        ]

    def stream(
        self,
        query: str | None = None,
        *,
        paged: bool = False,
        limit: int | None = None,
        **kwargs: Any,
    ) -> Iterator[NewsDocument]:
        self.validate_limit(limit)
        if limit == 0:
            return

        yielded = 0
        for item in self._articles:
            if query and query.lower() not in item["title"].lower():
                continue
            text = korpus.format_text(pages=item["pages"], paged=paged)
            yield NewsDocument(
                id=f"news:{item['id']}",
                source_id=item["id"],
                title=item["title"],
                date=item["date"],
                url=item["url"],
                outlet=self.outlet,
                **text.as_dict(),
            )
            yielded += 1
            if limit is not None and yielded >= limit:
                return
```

Once registered, the custom source works seamlessly through the exact same top-level API:

```python
print(korpus.list_sources())  # ['arxiv', 'news', 'openalex']

for article in korpus.stream("news", paged=True, source_kwargs={"outlet": "Global Gazette"}):
    print(article.id, article.outlet, article.pages)
```

For isolated environments where you do not want to modify the global registry, instantiate `korpus.SourceRegistry()` directly and pass `registry=...` to `korpus.stream(...)`.

## Error Handling

All library exceptions inherit from `korpus.KorpusError`:

- `korpus.UnknownSourceError` (also a `KeyError`): Raised when requesting an unregistered source name.
- `korpus.SourceNotFoundError`: Raised when an upstream resource returns 404 / not found.
- `korpus.SourceFetchError`: Raised on upstream HTTP, network, or response parsing failures.
- `korpus.RateLimitError` (subclass of `SourceFetchError`): Raised when upstream rate limits persist after retries are exhausted.

## Development

```bash
poetry install
poetry check --lock
poetry run pytest
poetry run ruff check .
poetry run mypy src tests
poetry build
```

## Releasing

Publishing to PyPI is automated via [`.github/workflows/release.yml`](.github/workflows/release.yml) using PyPI Trusted Publishing (OIDC).

### One-Time Setup

1. In PyPI project settings, add a **Trusted Publisher** for GitHub repository `kunlubrain/korpus` with workflow filename `release.yml` and environment name `pypi`.
2. In the GitHub repository settings, create an environment named `pypi` (optionally with required reviewers).

### Cutting a Release

1. Update the package version in `pyproject.toml` (for example, `poetry version patch`) and ensure `poetry.lock` is in sync:

   ```bash
   poetry version 0.1.1
   poetry check --lock
   ```

2. Run tests, linting, type checks, and a local build check:

   ```bash
   poetry run pytest
   poetry run ruff check .
   poetry run mypy src tests
   poetry build
   ```

3. Commit the version bump to `main`, then create and push a `v<version>` tag matching `pyproject.toml`:

   ```bash
   git tag v0.1.1
   git push origin v0.1.1
   ```

Pushing the tag triggers the release workflow, which verifies that the tag matches the package version, runs all checks, builds the wheel and source distribution, tests installing the wheel in a clean virtual environment, and publishes to PyPI.

## License

Apache-2.0
