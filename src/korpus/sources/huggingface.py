"""HuggingFace Datasets Server zero-disk streaming data source connector."""

from __future__ import annotations

import datetime as dt
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from importlib.metadata import PackageNotFoundError, version
from typing import Any, ClassVar, Literal, Self
from urllib.parse import quote

import httpx

from korpus.base import DataSource
from korpus.exceptions import SourceFetchError
from korpus.http import HttpClient, RateLimiter
from korpus.models import Document, WikipediaDocument
from korpus.pagination import paginate_offset
from korpus.registry import register_source
from korpus.text import filter_documents_by_search, format_text

ContentType = Literal["wikipedia"]

HUGGINGFACE_API_URL = "https://datasets-server.huggingface.co"
WIKIPEDIA_DATASET = "wikimedia/wikipedia"
DEFAULT_CONTENT_TYPE: ContentType = "wikipedia"
DEFAULT_LANGUAGE = "en"
DEFAULT_WIKIPEDIA_SNAPSHOT = "20231101"
DEFAULT_SPLIT = "train"
DEFAULT_MIN_REQUEST_INTERVAL = 0.2
DEFAULT_PAGE_SIZE = 20
MAX_PAGE_SIZE = 100
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_FACTOR = 0.5
DEFAULT_MAX_BACKOFF = 60.0
DEFAULT_JITTER = 0.0

_DATE_FIELD_CANDIDATES: tuple[str, ...] = (
    "date",
    "timestamp",
    "published",
    "publication_date",
    "published_at",
    "created_at",
    "updated_at",
    "last_modified",
)
_TEXT_FIELD_CANDIDATES: tuple[str, ...] = (
    "text",
    "extract",
    "body",
    "content",
    "document",
    "article",
    "markdown",
)
_TITLE_FIELD_CANDIDATES: tuple[str, ...] = ("title", "name", "heading")
_ID_FIELD_CANDIDATES: tuple[str, ...] = ("page_id", "pageid", "id", "doc_id", "document_id")
_URL_FIELD_CANDIDATES: tuple[str, ...] = ("url", "fullurl", "canonicalurl", "link")
_LANGUAGE_FIELD_CANDIDATES: tuple[str, ...] = ("language", "lang", "locale")
_AUTHOR_FIELD_CANDIDATES: tuple[str, ...] = (
    "authors",
    "author",
    "contributors",
    "contributor",
    "creators",
    "creator",
    "user",
)


class _UnsetType(Enum):
    UNSET = "UNSET"


_UNSET = _UnsetType.UNSET


@dataclass(frozen=True)
class _ParsedRow:
    """Intermediate parsed representation of a HuggingFace Datasets Server row."""

    source_id: str
    doc_id: str
    title: str
    date: dt.date | dt.datetime | None
    url: str | None
    language: str | None
    row_language: str | None
    page_id: int | None
    revision_id: int | None
    text: str | None
    pages: list[str] | None
    authors: tuple[str, ...]
    extra: dict[str, Any]
    has_date_metadata: bool


def _default_user_agent() -> str:
    try:
        pkg_version = version("korpus")
    except PackageNotFoundError:  # pragma: no cover - fallback when not installed
        pkg_version = "0.1.0"
    return f"korpus/{pkg_version} (https://github.com/kunlubrain/korpus)"


def _normalize_whitespace(text: str | None) -> str:
    if not text:
        return ""
    return " ".join(text.split())


def _clean_optional_str(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _clean_required_text(value: object, *, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__!r}.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{name} must not be blank.")
    return cleaned


def _clean_optional_text_param(value: object, *, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str or None, got {type(value).__name__!r}.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{name} must not be blank when provided.")
    return cleaned


def _parse_optional_int(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            return int(stripped)
    return None


def _validate_content_type(content_type: object) -> ContentType:
    if not isinstance(content_type, str):
        raise ValueError(
            f"Unsupported content_type {content_type!r}; expected 'wikipedia'."
        )
    cleaned = content_type.strip().lower()
    if cleaned != "wikipedia":
        raise ValueError(
            f"Unsupported content_type {content_type!r}; expected 'wikipedia'."
        )
    return "wikipedia"


def _parse_hf_date(raw: object) -> dt.date | dt.datetime | None:
    if isinstance(raw, dt.datetime):
        return raw
    if isinstance(raw, dt.date):
        return raw
    cleaned = _clean_optional_str(raw)
    if cleaned is None:
        return None
    normalized = f"{cleaned[:-1]}+00:00" if cleaned.endswith("Z") else cleaned
    try:
        if "T" in normalized or " " in normalized:
            return dt.datetime.fromisoformat(normalized)
        return dt.date.fromisoformat(normalized)
    except ValueError:
        return None


def _fallback_wikipedia_url(language: str, title: str) -> str:
    slug = quote(title.replace(" ", "_"), safe="/:()'")
    return f"https://{language}.wikipedia.org/wiki/{slug}"


def _config_matches_language(config: str, language: str) -> bool:
    lowered = config.strip().lower()
    return (
        lowered == language
        or lowered.endswith(f".{language}")
        or lowered.endswith(f"-{language}")
        or lowered.endswith(f"_{language}")
    )


def _infer_language_from_config(config: str) -> str | None:
    stripped = config.strip()
    if "." in stripped:
        _, _, suffix = stripped.rpartition(".")
        if suffix.replace("-", "").replace("_", "").isalpha() and 2 <= len(suffix) <= 12:
            return suffix.lower()
    return None


def _extract_error_detail(payload: Mapping[str, Any]) -> str | None:
    error_obj = payload.get("error")
    if not error_obj:
        return None
    if isinstance(error_obj, Mapping):
        return (
            _clean_optional_str(error_obj.get("message"))
            or _clean_optional_str(error_obj.get("info"))
            or _clean_optional_str(error_obj.get("error"))
            or str(error_obj)
        )
    return str(error_obj)


def _extract_splits(
    payload: Any,
    *,
    url: str | None = None,
) -> list[tuple[str, str]]:
    if not isinstance(payload, Mapping):
        raise SourceFetchError(
            "Unexpected HuggingFace Datasets Server /splits response: expected a JSON object.",
            url=url,
        )
    error_detail = _extract_error_detail(payload)
    if error_detail is not None:
        raise SourceFetchError(
            f"HuggingFace Datasets Server returned an error: {error_detail}",
            url=url,
        )

    raw_splits = payload.get("splits")
    if raw_splits is None:
        return []
    if not isinstance(raw_splits, Sequence) or isinstance(raw_splits, str | bytes):
        raise SourceFetchError(
            "Unexpected HuggingFace Datasets Server /splits response: 'splits' must be a list.",
            url=url,
        )

    parsed: list[tuple[str, str]] = []
    for entry in raw_splits:
        if not isinstance(entry, Mapping):
            raise SourceFetchError(
                "Unexpected HuggingFace Datasets Server /splits response: split item is invalid.",
                url=url,
            )
        config = _clean_optional_str(entry.get("config"))
        split = _clean_optional_str(entry.get("split"))
        if config is not None and split is not None:
            parsed.append((config, split))
    return parsed


def _select_config_and_split(
    splits: Sequence[tuple[str, str]],
    *,
    dataset: str,
    requested_config: str | None,
    requested_split: str | None,
    language: str | None,
    is_wikipedia: bool,
    url: str | None = None,
) -> tuple[str, str] | None:
    if not splits:
        raise SourceFetchError(
            f"No splits available for HuggingFace dataset {dataset!r}.",
            url=url,
        )

    if requested_config is not None:
        candidates = [(cfg, spl) for cfg, spl in splits if cfg == requested_config]
        if not candidates:
            if is_wikipedia:
                return None
            raise SourceFetchError(
                f"Config {requested_config!r} not found for HuggingFace dataset {dataset!r}.",
                url=url,
            )
        chosen_config = requested_config
    else:
        all_configs = list(dict.fromkeys(cfg for cfg, _ in splits))
        chosen_config = ""
        if language is not None:
            lang_configs = [cfg for cfg in all_configs if _config_matches_language(cfg, language)]
            if lang_configs:
                # Pick highest lexicographical config (e.g. latest YYYYMMDD.<lang> snapshot).
                chosen_config = sorted(lang_configs, reverse=True)[0]
            elif is_wikipedia:
                return None

        if not chosen_config:
            chosen_config = "default" if "default" in all_configs else all_configs[0]

    config_splits = [spl for cfg, spl in splits if cfg == chosen_config]
    if requested_split is not None:
        if requested_split not in config_splits:
            raise SourceFetchError(
                f"Split {requested_split!r} not found for {dataset!r} config {chosen_config!r}.",
                url=url,
            )
        return chosen_config, requested_split

    chosen_split = DEFAULT_SPLIT if DEFAULT_SPLIT in config_splits else config_splits[0]
    return chosen_config, chosen_split


def _extract_feature_names(payload: Mapping[str, Any]) -> set[str] | None:
    features = payload.get("features")
    if features is None:
        return None
    if not isinstance(features, Sequence) or isinstance(features, str | bytes):
        return None
    names: set[str] = set()
    for feature in features:
        if isinstance(feature, Mapping):
            name = _clean_optional_str(feature.get("name"))
            if name is not None:
                names.add(name)
    return names


def _extract_raw_rows(
    payload: Any,
    *,
    url: str | None = None,
) -> tuple[list[tuple[int, dict[str, Any], list[str]]], set[str] | None]:
    if not isinstance(payload, Mapping):
        raise SourceFetchError(
            "Unexpected HuggingFace Datasets Server response: expected a JSON object.",
            url=url,
        )
    error_detail = _extract_error_detail(payload)
    if error_detail is not None:
        raise SourceFetchError(
            f"HuggingFace Datasets Server returned an error: {error_detail}",
            url=url,
        )

    raw_rows = payload.get("rows")
    if raw_rows is None:
        return [], _extract_feature_names(payload)
    if not isinstance(raw_rows, Sequence) or isinstance(raw_rows, str | bytes):
        raise SourceFetchError(
            "Unexpected HuggingFace Datasets Server response: 'rows' must be a list.",
            url=url,
        )

    rows: list[tuple[int, dict[str, Any], list[str]]] = []
    for index, entry in enumerate(raw_rows):
        if not isinstance(entry, Mapping):
            raise SourceFetchError(
                "Unexpected HuggingFace Datasets Server response: row entry must be an object.",
                url=url,
            )
        row_obj = entry.get("row")
        if isinstance(row_obj, Mapping):
            row_idx = _parse_optional_int(entry.get("row_idx"))
            resolved_idx = row_idx if row_idx is not None else index
            raw_truncated = entry.get("truncated_cells")
            truncated = (
                [str(cell) for cell in raw_truncated if isinstance(cell, str)]
                if (
                    isinstance(raw_truncated, Sequence)
                    and not isinstance(raw_truncated, str | bytes)
                )
                else []
            )
            rows.append((resolved_idx, dict(row_obj), truncated))
        else:
            row_idx = _parse_optional_int(entry.get("row_idx"))
            resolved_idx = row_idx if row_idx is not None else index
            rows.append((resolved_idx, dict(entry), []))

    return rows, _extract_feature_names(payload)


def _extract_authors(row: Mapping[str, Any]) -> tuple[str, ...]:
    authors: list[str] = []
    seen: set[str] = set()

    def _add(raw_name: object) -> None:
        cleaned = _normalize_whitespace(_clean_optional_str(raw_name))
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            authors.append(cleaned)

    for field in _AUTHOR_FIELD_CANDIDATES:
        value = row.get(field)
        if value is None:
            continue
        if isinstance(value, str):
            _add(value)
        elif isinstance(value, Sequence) and not isinstance(value, bytes):
            for item in value:
                if isinstance(item, str):
                    _add(item)
                elif isinstance(item, Mapping):
                    _add(
                        item.get("name")
                        or item.get("display_name")
                        or item.get("user")
                        or item.get("username")
                    )
        elif isinstance(value, Mapping):
            _add(value.get("name") or value.get("display_name") or value.get("user"))

    return tuple(authors)


def _extract_row_language(row: Mapping[str, Any]) -> str | None:
    for field in _LANGUAGE_FIELD_CANDIDATES:
        raw = _clean_optional_str(row.get(field))
        if raw is not None:
            return DataSource.normalize_language(raw)
    return None


def _extract_row_text(row: Mapping[str, Any]) -> tuple[str | None, list[str] | None]:
    raw_pages = row.get("pages")
    if isinstance(raw_pages, Sequence) and not isinstance(raw_pages, str | bytes):
        pages = [item for item in raw_pages if isinstance(item, str)]
        return None, pages

    for field in _TEXT_FIELD_CANDIDATES:
        value = row.get(field)
        if isinstance(value, str):
            return value, None
    return None, None


def _extract_row_date(
    row: Mapping[str, Any],
    *,
    include_dates: bool,
) -> tuple[dt.date | dt.datetime | None, bool]:
    if not include_dates:
        return None, False

    has_date_field = False
    for field in _DATE_FIELD_CANDIDATES:
        if field in row:
            has_date_field = True
            parsed = _parse_hf_date(row.get(field))
            if parsed is not None:
                return parsed, True
    return None, has_date_field


def _parse_row(
    row: Mapping[str, Any],
    *,
    row_idx: int,
    truncated_cells: list[str],
    dataset: str,
    config: str,
    split: str,
    is_wikipedia: bool,
    config_language: str | None,
    active_language: str | None,
    include_dates: bool,
) -> _ParsedRow:
    page_id = _parse_optional_int(row.get("page_id") or row.get("pageid"))
    raw_id: object = None
    for field in _ID_FIELD_CANDIDATES:
        candidate = row.get(field)
        if candidate is not None and str(candidate).strip():
            raw_id = candidate
            break

    if page_id is None and raw_id is not None:
        page_id = _parse_optional_int(raw_id)

    revision_id = _parse_optional_int(row.get("revision_id") or row.get("revid"))

    raw_title: str | None = None
    for field in _TITLE_FIELD_CANDIDATES:
        raw_title = _clean_optional_str(row.get(field))
        if raw_title is not None:
            break

    source_id = str(raw_id).strip() if raw_id is not None else str(row_idx)
    title = _normalize_whitespace(raw_title) if raw_title is not None else (
        f"Article {source_id}" if is_wikipedia else f"Document {source_id}"
    )

    row_language = _extract_row_language(row)
    resolved_language = (
        row_language or config_language or (active_language if is_wikipedia else None)
    )

    if is_wikipedia and dataset == WIKIPEDIA_DATASET:
        lang_tag = resolved_language or DEFAULT_LANGUAGE
        doc_id = f"huggingface:wikipedia:{lang_tag}:{source_id}"
    else:
        doc_id = f"huggingface:{dataset}:{config}:{source_id}"

    url: str | None = None
    for field in _URL_FIELD_CANDIDATES:
        url = _clean_optional_str(row.get(field))
        if url is not None:
            break
    if url is None and is_wikipedia and raw_title is not None:
        url = _fallback_wikipedia_url(resolved_language or DEFAULT_LANGUAGE, raw_title)

    date, has_date_metadata = _extract_row_date(row, include_dates=include_dates)
    text, pages = _extract_row_text(row)
    authors = _extract_authors(row)

    extra: dict[str, Any] = {
        "dataset": dataset,
        "config": config,
        "split": split,
        "row_idx": row_idx,
    }
    if not is_wikipedia and resolved_language is not None:
        extra["language"] = resolved_language
    if truncated_cells:
        extra["truncated_cells"] = list(truncated_cells)

    return _ParsedRow(
        source_id=source_id,
        doc_id=doc_id,
        title=title,
        date=date,
        url=url,
        language=resolved_language,
        row_language=row_language,
        page_id=page_id,
        revision_id=revision_id,
        text=text,
        pages=pages,
        authors=authors,
        extra=extra,
        has_date_metadata=has_date_metadata,
    )


@register_source("huggingface")
class HuggingFaceSource(DataSource):
    """Zero-disk streaming connector for the HuggingFace Datasets Server HTTP API.

    Streams public HuggingFace datasets lazily via ``/rows``, ``/search``, and
    ``/splits`` endpoints on ``https://datasets-server.huggingface.co`` using
    offset pagination without writing dataset files or caches to local disk.
    """

    name: ClassVar[str] = "huggingface"

    def __init__(
        self,
        *,
        base_url: str = HUGGINGFACE_API_URL,
        content_type: str | None | _UnsetType = _UNSET,
        dataset: str | None = None,
        config: str | None = None,
        split: str | None = None,
        language: str | None | _UnsetType = _UNSET,
        wikipedia_snapshot: str | None = DEFAULT_WIKIPEDIA_SNAPSHOT,
        include_dates: bool = True,
        client: HttpClient | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout: float | httpx.Timeout = 30.0,
        user_agent: str | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
        max_backoff: float = DEFAULT_MAX_BACKOFF,
        jitter: float = DEFAULT_JITTER,
        requests_per_second: float | None = None,
        min_request_interval: float | None = None,
        rate_limiter: RateLimiter | None = None,
        page_size: int = DEFAULT_PAGE_SIZE,
        text_page_size: int | None = None,
        page_separator: str | None = "\f",
        join_separator: str = "\n\n",
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        cleaned_base_url = _clean_required_text(base_url, name="base_url").rstrip("/")
        cleaned_dataset = _clean_optional_text_param(dataset, name="dataset")
        cleaned_config = _clean_optional_text_param(config, name="config")
        cleaned_split = _clean_optional_text_param(split, name="split")
        cleaned_snapshot = _clean_optional_text_param(
            wikipedia_snapshot, name="wikipedia_snapshot"
        )

        resolved_content_type: ContentType | None
        if content_type is _UNSET:
            resolved_content_type = DEFAULT_CONTENT_TYPE if cleaned_dataset is None else None
        elif content_type is None:
            if cleaned_dataset is None:
                raise ValueError(
                    "Unsupported content_type None; provide content_type='wikipedia' or a dataset."
                )
            resolved_content_type = None
        else:
            resolved_content_type = _validate_content_type(content_type)

        resolved_dataset: str | None
        if resolved_content_type == "wikipedia" and cleaned_dataset is None:
            resolved_dataset = WIKIPEDIA_DATASET
        else:
            resolved_dataset = cleaned_dataset

        if language is _UNSET:
            self._language_explicit = False
            resolved_language: str | None = (
                DEFAULT_LANGUAGE if resolved_content_type == "wikipedia" else None
            )
        else:
            self._language_explicit = language is not None
            resolved_language = self.normalize_language(language)

        if page_size <= 0 or page_size > MAX_PAGE_SIZE:
            raise ValueError(
                f"page_size must be between 1 and {MAX_PAGE_SIZE}, got {page_size}."
            )
        if text_page_size is not None and text_page_size <= 0:
            raise ValueError(f"text_page_size must be positive, got {text_page_size}.")

        resolved_user_agent: str
        if user_agent is not None:
            if not isinstance(user_agent, str):
                raise TypeError(
                    f"user_agent must be a str or None, got {type(user_agent).__name__!r}."
                )
            stripped_ua = user_agent.strip()
            if not stripped_ua:
                raise ValueError("user_agent must not be blank when provided.")
            resolved_user_agent = stripped_ua
        else:
            resolved_user_agent = _default_user_agent()

        if client is not None and (
            transport is not None
            or rate_limiter is not None
            or requests_per_second is not None
            or min_request_interval is not None
        ):
            raise ValueError(
                "Provide either 'client' or ('transport' / rate parameters), not both."
            )

        provided_rate_controls = sum(
            opt is not None
            for opt in (rate_limiter, requests_per_second, min_request_interval)
        )
        if provided_rate_controls > 1:
            raise ValueError(
                "Provide at most one of 'rate_limiter', 'requests_per_second', "
                "or 'min_request_interval'."
            )

        self.base_url = cleaned_base_url
        self.content_type: ContentType | None = resolved_content_type
        self.dataset = resolved_dataset
        self.config = cleaned_config
        self.split = cleaned_split
        self.language = resolved_language
        self.wikipedia_snapshot = cleaned_snapshot
        self.include_dates = bool(include_dates)
        self.user_agent = resolved_user_agent
        self.page_size = page_size
        self.text_page_size = text_page_size
        self.page_separator = page_separator
        self.join_separator = join_separator
        self._explicit_content_type = content_type is not _UNSET

        if client is not None:
            self._client = client
            self._owns_client = False
        else:
            limiter_kwargs: dict[str, Any]
            if rate_limiter is not None:
                limiter_kwargs = {"rate_limiter": rate_limiter}
            elif requests_per_second is not None:
                limiter_kwargs = {"requests_per_second": requests_per_second}
            elif min_request_interval is not None:
                limiter_kwargs = {"min_request_interval": min_request_interval}
            else:
                limiter_kwargs = {"min_request_interval": DEFAULT_MIN_REQUEST_INTERVAL}

            self._client = HttpClient(
                timeout=timeout,
                user_agent=resolved_user_agent,
                max_retries=max_retries,
                backoff_factor=backoff_factor,
                max_backoff=max_backoff,
                jitter=jitter,
                transport=transport,
                sleep=sleep,
                **limiter_kwargs,
            )
            self._owns_client = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the owned :class:`~korpus.http.HttpClient`, if any."""
        if self._owns_client:
            self._client.close()

    def list_splits(self, dataset: str | None = None) -> list[tuple[str, str]]:
        """Query ``/splits`` for ``dataset`` (or ``self.dataset``) for ``(config, split)``."""
        target_dataset = (
            _clean_required_text(dataset, name="dataset")
            if dataset is not None
            else self.dataset
        )
        if target_dataset is None:
            raise ValueError("dataset must be provided to list splits.")
        splits_url = f"{self.base_url}/splits"
        payload = self._client.get_json(splits_url, params={"dataset": target_dataset})
        return _extract_splits(payload, url=splits_url)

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
    ) -> Iterator[Document]:
        """Stream documents from a HuggingFace dataset lazily over HTTP.

        Args:
            query: Optional search query routed to Datasets Server ``/search``.
                When ``None``, streams sequentially from ``/rows``.
            paged: When ``False`` (default), populate ``body`` and leave
                ``pages=None``. When ``True``, populate ``pages`` as
                ``list[str]`` and leave ``body=None``.
            since: Optional inclusive lower-bound date in ``YYYY-MM-DD`` ISO
                format (or :class:`datetime.date`). Filters rows when date/timestamp
                metadata is present, or returns an empty stream when unavailable.
            language: Optional ISO language code normalized via
                :meth:`normalize_language`. Selects language-specific configs
                (e.g. ``20231101.en`` for Wikipedia) or filters by language column
                when present.
            limit: Maximum number of documents to yield after any filtering, or
                ``None`` for all rows. ``0`` yields nothing without HTTP requests.
            search: Optional search pattern applied via
                :func:`~korpus.text.filter_documents_by_search` over ``body`` or
                ``pages`` while respecting ``limit``.
            include_authors: When ``True``, populate ``Document.authors`` from
                author/contributor fields when available; when ``False`` (default),
                leave ``Document.authors`` empty.
            **kwargs: Optional per-call overrides:
                ``content_type``, ``dataset``, ``config``, ``split``,
                ``wikipedia_snapshot``, ``offset``, ``page_size``,
                ``text_page_size``, ``page_separator``, ``join_separator``,
                ``include_dates``, ``resolve_splits``.
        """
        self.validate_limit(limit)
        since_date = self.parse_since(since)
        normalized_language = self.normalize_language(language)
        cleaned_query = _clean_optional_text_param(query, name="query")

        has_dataset_override = "dataset" in kwargs
        dataset_override = _clean_optional_text_param(kwargs.pop("dataset", None), name="dataset")
        has_content_type_override = "content_type" in kwargs
        raw_content_type = kwargs.pop("content_type", _UNSET)

        active_content_type: ContentType | None
        if has_content_type_override:
            if raw_content_type is None:
                resolved_ds = dataset_override or self.dataset
                if resolved_ds is None:
                    raise ValueError(
                        "Unsupported content_type None; provide content_type='wikipedia' "
                        "or a dataset."
                    )
                active_content_type = None
            else:
                active_content_type = _validate_content_type(raw_content_type)
        elif has_dataset_override and dataset_override is not None:
            if (
                (self._explicit_content_type and self.content_type == "wikipedia")
                or dataset_override == WIKIPEDIA_DATASET
            ):
                active_content_type = "wikipedia"
            else:
                active_content_type = None
        else:
            active_content_type = self.content_type

        active_dataset: str | None
        if dataset_override is not None:
            active_dataset = dataset_override
        elif active_content_type == "wikipedia":
            active_dataset = (
                self.dataset
                if self.content_type == "wikipedia" and self.dataset is not None
                else WIKIPEDIA_DATASET
            )
        else:
            active_dataset = self.dataset

        if active_dataset is None:
            raise ValueError("dataset must be provided when content_type is None.")

        config_override = _clean_optional_text_param(kwargs.pop("config", None), name="config")
        active_config = config_override if config_override is not None else self.config
        if (
            config_override is None
            and has_dataset_override
            and dataset_override != self.dataset
        ):
            active_config = None

        split_override = _clean_optional_text_param(kwargs.pop("split", None), name="split")
        active_split = split_override if split_override is not None else self.split
        if (
            split_override is None
            and has_dataset_override
            and dataset_override != self.dataset
        ):
            active_split = None

        snapshot_raw = kwargs.pop("wikipedia_snapshot", _UNSET)
        active_snapshot = (
            self.wikipedia_snapshot
            if snapshot_raw is _UNSET
            else _clean_optional_text_param(snapshot_raw, name="wikipedia_snapshot")
        )

        start_offset = kwargs.pop("offset", 0)
        if not isinstance(start_offset, int) or isinstance(start_offset, bool) or start_offset < 0:
            raise ValueError(f"offset must be a non-negative integer, got {start_offset!r}.")

        page_size_raw = kwargs.pop("page_size", self.page_size)
        page_size = int(page_size_raw)
        if page_size <= 0 or page_size > MAX_PAGE_SIZE:
            raise ValueError(
                f"page_size must be between 1 and {MAX_PAGE_SIZE}, got {page_size}."
            )

        text_page_size: int | None = kwargs.pop("text_page_size", self.text_page_size)
        if text_page_size is not None and text_page_size <= 0:
            raise ValueError(f"text_page_size must be positive, got {text_page_size}.")

        page_separator: str | None = kwargs.pop("page_separator", self.page_separator)
        join_separator: str = kwargs.pop("join_separator", self.join_separator)
        include_dates = bool(kwargs.pop("include_dates", self.include_dates))
        resolve_splits = bool(kwargs.pop("resolve_splits", False))

        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise TypeError(
                f"Unexpected keyword argument(s) for HuggingFaceSource.stream(): {unknown}"
            )

        # Validate search pattern eagerly even if limit == 0 or since is unsupported.
        filter_documents_by_search((), search, limit=limit)

        if not include_dates and since_date is not None:
            return self.empty_stream()

        if limit == 0:
            return self.empty_stream()

        is_wikipedia = active_content_type == "wikipedia"
        if normalized_language is not None:
            active_language: str | None = normalized_language
            explicit_language = True
        elif self._language_explicit:
            active_language = self.language
            explicit_language = self.language is not None
        elif is_wikipedia:
            inferred = _infer_language_from_config(active_config) if active_config else None
            active_language = inferred or self.language or DEFAULT_LANGUAGE
            explicit_language = False
        else:
            active_language = None
            explicit_language = False

        documents = self._iter_documents(
            dataset=active_dataset,
            requested_config=active_config,
            requested_split=active_split,
            is_wikipedia=is_wikipedia,
            wikipedia_snapshot=active_snapshot,
            active_language=active_language,
            explicit_language=explicit_language,
            query=cleaned_query,
            start_offset=start_offset,
            page_size=page_size,
            include_dates=include_dates,
            include_authors=include_authors,
            since_date=since_date,
            paged=paged,
            limit=limit,
            has_search=search is not None,
            text_page_size=text_page_size,
            page_separator=page_separator,
            join_separator=join_separator,
            resolve_splits=resolve_splits,
        )
        return filter_documents_by_search(documents, search, limit=limit)

    def _resolve_target(
        self,
        *,
        dataset: str,
        requested_config: str | None,
        requested_split: str | None,
        is_wikipedia: bool,
        wikipedia_snapshot: str | None,
        active_language: str | None,
        resolve_splits: bool,
    ) -> tuple[str, str] | None:
        if (
            not resolve_splits
            and is_wikipedia
            and dataset == WIKIPEDIA_DATASET
            and wikipedia_snapshot is not None
        ):
            lang = active_language or DEFAULT_LANGUAGE
            cfg = requested_config or f"{wikipedia_snapshot}.{lang}"
            spl = requested_split or DEFAULT_SPLIT
            return cfg, spl

        if not resolve_splits and requested_config is not None and requested_split is not None:
            return requested_config, requested_split

        splits = self.list_splits(dataset)
        return _select_config_and_split(
            splits,
            dataset=dataset,
            requested_config=requested_config,
            requested_split=requested_split,
            language=active_language,
            is_wikipedia=is_wikipedia,
            url=f"{self.base_url}/splits",
        )

    def _iter_documents(
        self,
        *,
        dataset: str,
        requested_config: str | None,
        requested_split: str | None,
        is_wikipedia: bool,
        wikipedia_snapshot: str | None,
        active_language: str | None,
        explicit_language: bool,
        query: str | None,
        start_offset: int,
        page_size: int,
        include_dates: bool,
        include_authors: bool,
        since_date: dt.date | None,
        paged: bool,
        limit: int | None,
        has_search: bool,
        text_page_size: int | None,
        page_separator: str | None,
        join_separator: str,
        resolve_splits: bool,
    ) -> Iterator[Document]:
        target = self._resolve_target(
            dataset=dataset,
            requested_config=requested_config,
            requested_split=requested_split,
            is_wikipedia=is_wikipedia,
            wikipedia_snapshot=wikipedia_snapshot,
            active_language=active_language,
            resolve_splits=resolve_splits,
        )
        if target is None:
            return

        config, split = target
        config_language = _infer_language_from_config(config)
        effective_language = config_language or active_language

        config_encodes_language = (
            explicit_language
            and active_language is not None
            and _config_matches_language(config, active_language)
        )
        needs_client_language_filter = (
            explicit_language and active_language is not None and not config_encodes_language
        )
        needs_client_filtering = (
            (since_date is not None) or has_search or needs_client_language_filter
        )
        upstream_limit = None if needs_client_filtering else limit

        endpoint = f"{self.base_url}/search" if query is not None else f"{self.base_url}/rows"
        dataset_lacks_dates = False
        has_language_feature = False
        known_total: int | None = None

        def fetch_page(offset: int, batch_limit: int) -> list[_ParsedRow]:
            nonlocal dataset_lacks_dates, has_language_feature, known_total
            if known_total is not None and offset >= known_total:
                return []
            params: dict[str, Any] = {
                "dataset": dataset,
                "config": config,
                "split": split,
                "offset": offset,
                "length": batch_limit,
            }
            if query is not None:
                params["query"] = query

            payload = self._client.get_json(endpoint, params=params)
            raw_rows, feature_names = _extract_raw_rows(payload, url=endpoint)
            if isinstance(payload, Mapping):
                total_val = _parse_optional_int(payload.get("num_rows_total"))
                if total_val is not None:
                    known_total = total_val
            if not raw_rows:
                return []

            if feature_names is not None and any(
                name in _LANGUAGE_FIELD_CANDIDATES for name in feature_names
            ):
                has_language_feature = True

            parsed_rows = [
                _parse_row(
                    row,
                    row_idx=row_idx,
                    truncated_cells=truncated,
                    dataset=dataset,
                    config=config,
                    split=split,
                    is_wikipedia=is_wikipedia,
                    config_language=config_language,
                    active_language=effective_language,
                    include_dates=include_dates,
                )
                for row_idx, row, truncated in raw_rows
            ]

            if since_date is not None:
                has_feature_date = (
                    feature_names is not None
                    and any(name in _DATE_FIELD_CANDIDATES for name in feature_names)
                )
                has_row_date = any(item.has_date_metadata for item in parsed_rows)
                if not has_feature_date and not has_row_date:
                    dataset_lacks_dates = True
                    return []

            return parsed_rows

        for parsed in paginate_offset(
            fetch_page,
            page_size=page_size,
            start_offset=start_offset,
            limit=upstream_limit,
        ):
            if dataset_lacks_dates:
                return

            if needs_client_language_filter and active_language is not None:
                if parsed.row_language is not None:
                    if parsed.row_language != active_language:
                        continue
                elif has_language_feature:
                    continue

            if since_date is not None:
                if parsed.date is None:
                    continue
                row_date = (
                    parsed.date.date() if isinstance(parsed.date, dt.datetime) else parsed.date
                )
                if row_date < since_date:
                    continue

            text_content = format_text(
                text=parsed.text,
                pages=parsed.pages,
                paged=paged,
                page_size=text_page_size,
                page_separator=page_separator,
                join_separator=join_separator,
            )
            authors = list(parsed.authors) if include_authors else []

            if is_wikipedia:
                yield WikipediaDocument(
                    id=parsed.doc_id,
                    source_id=parsed.source_id,
                    title=parsed.title,
                    date=parsed.date,
                    url=parsed.url,
                    language=parsed.language,
                    page_id=parsed.page_id,
                    revision_id=parsed.revision_id,
                    authors=authors,
                    extra=dict(parsed.extra),
                    **text_content.as_dict(),
                )
            else:
                yield Document(
                    id=parsed.doc_id,
                    source_id=parsed.source_id,
                    title=parsed.title,
                    date=parsed.date,
                    url=parsed.url,
                    authors=authors,
                    extra=dict(parsed.extra),
                    **text_content.as_dict(),
                )


__all__ = [
    "DEFAULT_BACKOFF_FACTOR",
    "DEFAULT_CONTENT_TYPE",
    "DEFAULT_JITTER",
    "DEFAULT_LANGUAGE",
    "DEFAULT_MAX_BACKOFF",
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_MIN_REQUEST_INTERVAL",
    "DEFAULT_PAGE_SIZE",
    "DEFAULT_SPLIT",
    "DEFAULT_WIKIPEDIA_SNAPSHOT",
    "HUGGINGFACE_API_URL",
    "MAX_PAGE_SIZE",
    "WIKIPEDIA_DATASET",
    "ContentType",
    "HuggingFaceSource",
]
