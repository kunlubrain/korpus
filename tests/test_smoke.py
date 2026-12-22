"""Baseline smoke tests for the korpus package."""

import korpus
import korpus.sources


def test_package_import_and_version() -> None:
    """Verify that korpus can be imported and exposes a non-empty version string."""
    assert isinstance(korpus.__version__, str)
    assert korpus.__version__ != ""


def test_default_sources_registered_and_exported() -> None:
    """Verify built-in sources and document models are registered and exported on import."""
    assert korpus.list_sources() == ["arxiv", "github", "huggingface", "openalex", "wikimedia"]
    assert set(korpus.sources.__all__) >= {
        "ArxivSource",
        "GitHubSource",
        "HuggingFaceSource",
        "OpenAlexSource",
        "WikimediaSource",
    }
    assert korpus.GitHubSource is korpus.sources.GitHubSource
    assert korpus.WikimediaSource is korpus.sources.WikimediaSource
    assert korpus.HuggingFaceSource is korpus.sources.HuggingFaceSource
    assert hasattr(korpus, "GitHubDocument")
    assert hasattr(korpus, "WikipediaDocument")
    assert hasattr(korpus, "BookDocument")
