"""Baseline smoke tests for the korpus package."""

import korpus


def test_package_import_and_version() -> None:
    """Verify that korpus can be imported and exposes a non-empty version string."""
    assert isinstance(korpus.__version__, str)
    assert korpus.__version__ != ""
