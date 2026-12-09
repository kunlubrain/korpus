"""korpus: fetch common data sources such as scientific papers."""

from importlib.metadata import PackageNotFoundError, version

from korpus.models import Document, ScientificPaperDocument

try:
    __version__ = version("korpus")
except PackageNotFoundError:  # pragma: no cover - fallback when not installed
    __version__ = "0.1.0"

__all__ = ["Document", "ScientificPaperDocument", "__version__"]
