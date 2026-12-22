"""korpus: fetch common data sources such as scientific papers."""

from importlib.metadata import PackageNotFoundError, version

from korpus.base import DataSource
from korpus.exceptions import (
    KorpusError,
    RateLimitError,
    SourceFetchError,
    SourceNotFoundError,
)
from korpus.http import HttpClient, RateLimiter
from korpus.models import (
    BookDocument,
    Document,
    GitHubDocument,
    ScientificPaperDocument,
    WikipediaDocument,
)
from korpus.pagination import paginate_cursor, paginate_offset
from korpus.registry import (
    SourceRegistry,
    UnknownSourceError,
    default_registry,
    get_source,
    list_sources,
    register_source,
    stream,
)
from korpus.sources import (
    ArxivSource,
    GitHubSource,
    HuggingFaceSource,
    OpenAlexSource,
    WikimediaSource,
)
from korpus.text import (
    TextContent,
    filter_documents_by_search,
    format_text,
    join_pages,
    matches_search,
    split_pages,
)

try:
    __version__ = version("korpus")
except PackageNotFoundError:  # pragma: no cover - fallback when not installed
    __version__ = "0.1.0"

__all__ = [
    "ArxivSource",
    "BookDocument",
    "DataSource",
    "Document",
    "GitHubDocument",
    "GitHubSource",
    "HttpClient",
    "HuggingFaceSource",
    "KorpusError",
    "OpenAlexSource",
    "RateLimitError",
    "RateLimiter",
    "ScientificPaperDocument",
    "SourceFetchError",
    "SourceNotFoundError",
    "SourceRegistry",
    "TextContent",
    "UnknownSourceError",
    "WikimediaSource",
    "WikipediaDocument",
    "__version__",
    "default_registry",
    "filter_documents_by_search",
    "format_text",
    "get_source",
    "join_pages",
    "list_sources",
    "matches_search",
    "paginate_cursor",
    "paginate_offset",
    "register_source",
    "split_pages",
    "stream",
]
