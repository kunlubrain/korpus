"""Built-in data source connectors for korpus."""

from korpus.sources.arxiv import ArxivSource
from korpus.sources.github import GitHubSource
from korpus.sources.huggingface import HuggingFaceSource
from korpus.sources.openalex import OpenAlexSource
from korpus.sources.wikimedia import WikimediaSource

__all__ = [
    "ArxivSource",
    "GitHubSource",
    "HuggingFaceSource",
    "OpenAlexSource",
    "WikimediaSource",
]
