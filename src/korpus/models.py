"""Core document data models and validation rules for korpus."""

import datetime as dt
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Document(BaseModel):
    """Base document schema shared across all korpus data sources.

    Supports either a single ``body`` string or a list of ``pages``, enforcing
    mutual exclusivity between the two. Sources can attach arbitrary metadata
    via ``extra`` or define typed subclasses (such as
    :class:`ScientificPaperDocument`) for domain-specific fields.
    """

    model_config = ConfigDict(validate_assignment=True)

    id: str
    title: str
    date: dt.date | dt.datetime | None = None
    body: str | None = None
    pages: list[str] | None = None
    url: str | None = None
    source_id: str | None = None
    authors: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_body_and_pages_mutually_exclusive(self) -> Self:
        if self.body is not None and self.pages is not None:
            raise ValueError("body and pages are mutually exclusive; provide at most one.")
        return self


class ScientificPaperDocument(Document):
    """Document model for scientific papers with bibliographic metadata."""

    doi: str | None = None


class WikipediaDocument(Document):
    """Document model for Wikipedia articles with page and revision metadata."""

    language: str | None = None
    page_id: int | None = None
    revision_id: int | None = None


class BookDocument(Document):
    """Document model for books and publications with bibliographic metadata."""

    language: str | None = None
    isbn: str | None = None
    publisher: str | None = None
    dataset: str | None = None


__all__ = ["BookDocument", "Document", "ScientificPaperDocument", "WikipediaDocument"]
