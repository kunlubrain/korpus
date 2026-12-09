"""korpus: fetch common data sources such as scientific papers."""

from importlib.metadata import PackageNotFoundError, version

from korpus.base import DataSource
from korpus.models import Document, ScientificPaperDocument
from korpus.registry import (
    SourceRegistry,
    UnknownSourceError,
    default_registry,
    get_source,
    list_sources,
    register_source,
)

try:
    __version__ = version("korpus")
except PackageNotFoundError:  # pragma: no cover - fallback when not installed
    __version__ = "0.1.0"

__all__ = [
    "DataSource",
    "Document",
    "ScientificPaperDocument",
    "SourceRegistry",
    "UnknownSourceError",
    "__version__",
    "default_registry",
    "get_source",
    "list_sources",
    "register_source",
]
