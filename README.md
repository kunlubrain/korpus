# korpus

A Python corpus library for streaming documents from heterogeneous data sources (such as arXiv, OpenAlex, Wikimedia, HuggingFace, and GitHub) behind one uniform, typed interface.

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
print(korpus.list_sources())  # ['arxiv', 'github', 'huggingface', 'openalex', 'wikimedia']

# Stream using the unified parameters across any registered source
for doc in korpus.stream(
    "openalex",
    since="2024-01-01",
    language="en",
    search="thalamus memory",
    limit=10,
    include_authors=True,
    source_kwargs={"mailto": "you@example.org"},
):
    print(doc.id, doc.title, doc.authors)
```

### Common Stream Parameters

Every `DataSource.stream(...)` and `korpus.stream(...)` call accepts the same core keyword options:

| Parameter | Type | Default | Semantics & Fallback Behavior |
| --- | --- | --- | --- |
| `paged` | `bool` | `False` | `False` populates `doc.body` (`pages=None`); `True` populates `doc.pages` (`body=None`). |
| `since` | `str \| datetime.date \| None` | `None` | Inclusive lower-bound `YYYY-MM-DD` date. Sources without date filtering validate `since` and return an empty stream (`[]`). |
| `language` | `str \| None` | `None` | ISO language code (e.g. `"en"`, normalized to lowercase). Filters natively where supported (`openalex`, `wikimedia`, `huggingface`), or is validated and ignored (returning all documents) where unsupported (`arxiv`). |
| `limit` | `int \| None` | `None` | Maximum number of documents to yield (after any client-side filtering). `None` yields all available documents; `0` yields nothing without fetching upstream records. |
| `search` | `str \| None` | `None` | Search query string (e.g. `"thalamus memory"`). Uses native source search when available, or falls back to case-insensitive `re.search` over `body` (`paged=False`) and `pages` (`paged=True`). |
| `include_authors` | `bool` | `False` | When `False`, leaves `doc.authors == []`. When `True`, populates `doc.authors` if available from the source, or leaves `[]` when unavailable. |

### Streaming arXiv (`paged=False` and `paged=True`)

By default (`paged=False`), documents populate `body` as a single string and leave `pages=None`:

```python
import datetime as dt
import korpus

for doc in korpus.stream(
    "arxiv",
    "cat:cs.CL",
    since=dt.date(2024, 1, 1),
    search="attention",
    language="en",        # validated and ignored (arXiv has no language filter)
    limit=5,
    include_authors=True,
):
    print(doc.id, doc.title, doc.authors)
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
    # Native search + since filtering via search_query
    for doc in arxiv.stream(
        "ti:transformers",
        since="2024-06-01",
        sort_by="submittedDate",
        include_authors=True,
        limit=10,
    ):
        print(doc.id, doc.authors)

    # id_list-only lookup: search falls back to client-side case-insensitive re.search
    # over body (paged=False) or pages (paged=True), while since yields []
    for doc in arxiv.stream(
        id_list=["2401.00001v1", "2401.00002v1"],
        paged=True,
        search=r"thalamus\s+memory",
        limit=1,
    ):
        print(doc.id, doc.pages)
```

### Streaming OpenAlex (`paged=False` and `paged=True`)

Pass source constructor options (such as `mailto` for OpenAlex's polite pool or `api_key`) via `source_kwargs` in `korpus.stream(...)`, or instantiate the source via `korpus.get_source(...)`:

> **Note:** On OpenAlex, `query` and `search` both map to OpenAlex's native `search` parameter and are mutually exclusive (providing both raises `ValueError`). `since` appends `from_publication_date:<YYYY-MM-DD>` and `language` appends `language:<code>` to OpenAlex's `filter` parameter.

```python
import korpus

# Unpaged mode (paged=False, default): doc.body is populated, doc.pages is None
for doc in korpus.stream(
    "openalex",
    since="2024-01-01",
    language="en",
    search="large language models",
    limit=5,
    include_authors=True,
    source_kwargs={"mailto": "you@example.org"},
    filter="is_oa:true",
    sort="cited_by_count:desc",
):
    print(doc.id, doc.title, doc.authors, doc.doi)
    print(doc.body)

# Paged mode (paged=True): doc.pages is populated, doc.body is None
with korpus.get_source("openalex", mailto="you@example.org") as openalex:
    for doc in openalex.stream(
        "corpus linguistics",
        paged=True,
        since="2024-01-01",
        language="en",
        limit=5,
        include_authors=True,
    ):
        print(doc.id, doc.authors, doc.pages)
```

### Streaming Wikimedia (`wikimedia`)

`WikimediaSource` (`"wikimedia"`) streams Wikipedia articles lazily from the MediaWiki Action API (`https://{language}.wikipedia.org/w/api.php`) using `continue` cursor pagination without downloading database dumps or writing files to disk.

- **Supported `content_type`**: `"wikipedia"` (default).
- **Query behavior**: Passing `query` uses MediaWiki `generator=search`; omitting `query` streams articles sequentially via `generator=allpages`.
- **Rate-limit courtesy & retries**: Built-in polite throttling defaults to `min_request_interval=0.5` seconds between requests (configurable via `min_request_interval`, `requests_per_second`, or a `korpus.RateLimiter`) along with exponential backoff (`max_retries=3`, `backoff_factor=0.5`, `max_backoff=60.0`, `jitter=0.0`, honoring `Retry-After` headers on HTTP 429/5xx) and a descriptive `user_agent`.

```python
import korpus

# Unpaged search with polite rate-limit courtesy options
for doc in korpus.stream(
    "wikimedia",
    query="Thalamus",
    language="en",
    limit=2,
    include_authors=True,
    source_kwargs={
        "min_request_interval": 0.5,  # or requests_per_second=2.0
        "max_retries": 3,
        "backoff_factor": 0.5,
        "user_agent": "my-research-app/0.1 (mailto:you@example.org)",
    },
):
    print(doc.id, doc.title, doc.page_id, doc.revision_id, doc.authors)
    print(doc.body)

# Paged mode (paged=True): doc.pages is populated, doc.body is None
with korpus.get_source("wikimedia", requests_per_second=1.0) as wiki:
    for doc in wiki.stream(paged=True, language="fr", limit=2):
        print(doc.id, doc.title, doc.pages)
```

### Streaming HuggingFace (`huggingface`)

`HuggingFaceSource` (`"huggingface"`) streams public corpora lazily via the HuggingFace Datasets Server HTTP API (`https://datasets-server.huggingface.co` `/splits`, `/rows`, and `/search`) using offset pagination with zero local disk downloads or caches.

- **Supported `content_type` values**:
  - `"wikipedia"` (default): streams `wikimedia/wikipedia` (default `wikipedia_snapshot="20231101"`, e.g. `20231101.en`) and yields `WikipediaDocument`.
  - `"books"`: streams curated book/PDF collections via `collection` (`"finepdfs"` for `HuggingFaceFW/finepdfs`, or `"common_corpus"` for `PleIAs/common_corpus`) and yields `BookDocument`.
  - Custom `dataset="..."`: stream any public HuggingFace dataset (with optional `config`, `split`, and `content_type=None`), yielding `Document`.
- **Rate-limit courtesy**: Defaults to `min_request_interval=0.2` seconds (`max_retries=3`, `backoff_factor=0.5`, `max_backoff=60.0`, `jitter=0.0`), customizable via `min_request_interval`, `requests_per_second`, or `rate_limiter`.

```python
import korpus

# Stream Wikipedia articles from HuggingFace
for doc in korpus.stream(
    "huggingface",
    content_type="wikipedia",
    language="en",
    limit=2,
):
    print(doc.id, doc.title, doc.url)
    print(doc.body)

# Stream 1 book in paged mode from HuggingFaceFW/finepdfs and inspect its first 2 pages
for book in korpus.stream(
    "huggingface",
    content_type="books",
    collection="finepdfs",
    language="en",
    paged=True,
    limit=1,
):
    print(book.id, book.title, book.dataset)
    for page in (book.pages or [])[:2]:
        print(page)

# Search PleIAs/common_corpus
for book in korpus.stream(
    "huggingface",
    "ethics",
    content_type="books",
    collection="common_corpus",
    paged=True,
    limit=1,
):
    print(book.id, book.title, book.publisher, book.pages)
```

### Streaming GitHub (`github`)

`GitHubSource` (`"github"`) streams public GitHub repositories via GitHub's REST API without requiring authentication by default (an optional `GITHUB_TOKEN` environment variable or `token=` parameter increases rate limits).

- **Keyword search ranked by stars**: Searches `GET /search/repositories` with `sort=stars` and `order=desc` (up to `100` results per request, default `30`).
- **Recency & language filters**: Supports `created_within_days` (e.g. `30`), `since` (`YYYY-MM-DD`), and `language` (e.g. `"python"`).
- **Direct lookup by numeric ID**: Pass `repo_id=<int>` to `stream(...)` or call `source.get_by_id(<int>)` to fetch current star count and metadata by numeric repository ID.
- **Optional README & diagram image extraction**: Set `include_readme=True` to populate `body`/`pages` from the raw README and extract non-badge diagram/screenshot URLs into `doc.image_urls`.

```python
import korpus

# Search repositories ranked by total stars (created within the last 30 days)
for repo in korpus.stream(
    "github",
    "AI agent",
    created_within_days=30,
    language="python",
    limit=5,
    include_readme=True,
    include_authors=True,
):
    print(repo.id, repo.stargazers_count, repo.url)
    print(repo.image_urls)
    print(repo.body)

# Direct lookup by numeric GitHub repository ID
with korpus.get_source("github") as gh:
    repo = gh.get_by_id(552661142, include_readme=True)
    print(repo.id, repo.stargazers_count, repo.image_urls)
```

## Runnable Examples

Standalone scripts in `examples/` demonstrate streaming tiny samples with zero disk downloads:

```bash
# Stream and print 2 Wikipedia articles (supports --source wikimedia|huggingface, --query, --language, --limit, --paged)
poetry run python examples/read_wikipedia.py
poetry run python examples/read_wikipedia.py --source huggingface --language en --limit 2

# Stream 1 book/PDF in paged mode and print only the first 2 pages (supports --collection finepdfs|common_corpus, --language, --query, --max-pages)
poetry run python examples/read_book_pages.py
poetry run python examples/read_book_pages.py --collection common_corpus --language en --max-pages 2

# Stream top GitHub repositories by stars (supports --query, --created-within-days, --language, --repo-id, --limit, --include-readme)
poetry run python examples/read_github.py
poetry run python examples/read_github.py --query "AI agent" --created-within-days 30 --limit 3 --include-readme
```

## Document Schema Reference

All sources yield Pydantic v2 `korpus.Document` instances (or domain-specific subclasses such as `korpus.ScientificPaperDocument`, `korpus.WikipediaDocument`, and `korpus.BookDocument`).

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
| `authors` | `list[str]` | `[]` | Author names when `include_authors=True` and available from the source; otherwise `[]`. |
| `extra` | `dict[str, Any]` | `{}` | Arbitrary source-specific metadata (e.g. `authors`, `categories`, `pdf_url`, `cited_by_count`, `venue`). |

### Mutual Exclusivity of `body` and `pages`

`Document` enforces mutual exclusivity between `body` and `pages` at construction and assignment time (`validate_assignment=True`):

- `paged=False` (default): `body` is populated (when text is available) and `pages` is `None`.
- `paged=True`: `pages` is populated as `list[str]` (when text is available) and `body` is `None`.
- Metadata-only records (no text available): both `body` and `pages` are `None`.
- Passing or assigning both `body` and `pages` as non-`None` raises a `ValueError`.

### Domain-Specific Subclasses (`ScientificPaperDocument`, `WikipediaDocument`, `BookDocument`, `GitHubDocument`)

Built-in connectors yield typed `Document` subclasses where applicable:

- `ScientificPaperDocument` (`arxiv`, `openalex`):

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `doi` | `str \| None` | `None` | Normalized Digital Object Identifier (DOI), when available. |

- `WikipediaDocument` (`wikimedia`, `huggingface` with `content_type="wikipedia"`):

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `language` | `str \| None` | `None` | Normalized Wikipedia language edition code (e.g. `"en"`). |
| `page_id` | `int \| None` | `None` | Numeric MediaWiki page ID, when available. |
| `revision_id` | `int \| None` | `None` | Numeric revision ID, when available. |

- `BookDocument` (`huggingface` with `content_type="books"`):

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `language` | `str \| None` | `None` | Document or collection language code, when available. |
| `isbn` | `str \| None` | `None` | ISBN identifier, when available. |
| `publisher` | `str \| None` | `None` | Publisher or imprint name, when available. |
| `dataset` | `str \| None` | `None` | Upstream dataset name (e.g. `"HuggingFaceFW/finepdfs"` or `"PleIAs/common_corpus"`). |

- `GitHubDocument` (`github`):

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `repo_id` | `int \| None` | `None` | Numeric GitHub repository ID. |
| `description` | `str \| None` | `None` | Repository description, when available. |
| `stargazers_count` | `int` | `0` | Total GitHub stars. |
| `forks_count` | `int` | `0` | Total repository forks. |
| `language` | `str \| None` | `None` | Primary repository programming language. |
| `topics` | `list[str]` | `[]` | Repository topic tags. |
| `default_branch` | `str \| None` | `None` | Default branch name (e.g. `"main"`). |
| `image_urls` | `list[str]` | `[]` | Non-badge diagram/screenshot URLs extracted when `include_readme=True`. |

Custom sources can either yield `Document` directly with metadata in `extra` or define their own `Document` subclass for typed domain fields.

## Implementing and Registering a Custom Source

To add a new heterogeneous data source (such as `"news"` or `"patent"`):

1. **(Optional)** Subclass `korpus.Document` to add typed domain fields.
2. Subclass `korpus.DataSource` and implement `stream(self, query=None, *, paged=False, since=None, language=None, limit=None, search=None, include_authors=False, **kwargs)`.
3. Use `DataSource` and text helpers so behavior matches built-in sources:
   - `self.validate_limit(limit)` to enforce non-negative limits.
   - `self.parse_since(since)` to validate/parse `YYYY-MM-DD` dates (and return `self.empty_stream()` when a date filter is unsupported).
   - `self.normalize_language(language)` to validate/normalize language codes (filter when supported, or ignore when unsupported).
   - `korpus.format_text(..., paged=paged)` so `paged=False` and `paged=True` remain consistent.
   - `korpus.filter_documents_by_search(docs, search, limit=limit)` for case-insensitive `re.search` over `body`/`pages` when native search is unavailable.
   - Populate `authors=...` only when `include_authors=True` (otherwise `[]`).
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
                "language": "en",
                "authors": ["Alice Reporter"],
                "pages": ["Lead paragraph.", "Second paragraph on thalamus memory."],
                "url": "https://news.example.org/news-1",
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
    ) -> Iterator[NewsDocument]:
        self.validate_limit(limit)
        since_date = self.parse_since(since)
        normalized_language = self.normalize_language(language)

        def _iter_matching() -> Iterator[NewsDocument]:
            if limit == 0:
                return
            for item in self._articles:
                if query and query.lower() not in item["title"].lower():
                    continue
                if since_date is not None and item["date"] < since_date:
                    continue
                if normalized_language is not None and item["language"] != normalized_language:
                    continue
                text = korpus.format_text(pages=item["pages"], paged=paged)
                yield NewsDocument(
                    id=f"news:{item['id']}",
                    source_id=item["id"],
                    title=item["title"],
                    date=item["date"],
                    url=item["url"],
                    authors=list(item["authors"]) if include_authors else [],
                    outlet=self.outlet,
                    **text.as_dict(),
                )

        return korpus.filter_documents_by_search(_iter_matching(), search, limit=limit)
```

Once registered, the custom source works seamlessly through the exact same top-level API:

```python
print(korpus.list_sources())  # ['arxiv', 'huggingface', 'news', 'openalex', 'wikimedia']

for article in korpus.stream(
    "news",
    paged=True,
    since="2026-01-01",
    language="en",
    search="thalamus memory",
    limit=5,
    include_authors=True,
    source_kwargs={"outlet": "Global Gazette"},
):
    print(article.id, article.outlet, article.authors, article.pages)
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
