"""GitHub REST API data source connector."""

from __future__ import annotations

import datetime as dt
import os
import re
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, ClassVar, Self
from urllib.parse import urljoin, urlparse

import httpx

from korpus.base import DataSource
from korpus.exceptions import RateLimitError, SourceFetchError, SourceNotFoundError
from korpus.http import HttpClient, RateLimiter
from korpus.models import GitHubDocument
from korpus.registry import register_source
from korpus.text import filter_documents_by_search, format_text

GITHUB_API_URL = "https://api.github.com"
GITHUB_RAW_CONTENT_URL = "https://raw.githubusercontent.com"

DEFAULT_LIMIT = 30
MAX_LIMIT = 100
DEFAULT_CREATED_WITHIN_DAYS = 30
DEFAULT_README_IMAGE_SCAN_CHARS = 1628
DEFAULT_MIN_REQUEST_INTERVAL = 0.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_FACTOR = 0.5

DEFAULT_ACCEPT_HEADER = "application/vnd.github+json"
README_RAW_ACCEPT_HEADER = "application/vnd.github.raw+json"

BADGE_DOMAINS: frozenset[str] = frozenset(
    {
        "shields.io",
        "img.shields.io",
        "badge.fury.io",
        "badgen.net",
        "codecov.io",
        "coveralls.io",
        "travis-ci.org",
        "travis-ci.com",
        "circleci.com",
        "david-dm.org",
        "goreportcard.com",
        "pepy.tech",
    }
)

_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(\s*([^)\s]+)(?:\s+[\"'][^\"']*[\"'])?\s*\)")
_HTML_IMAGE_RE = re.compile(r"<img\b[^>]*?\bsrc\s*=\s*[\"']([^\"']+)[\"']", re.IGNORECASE)
_ATX_HEADING_RE = re.compile(r"^\s*#{1,6}\s+.+$")


def _clean_optional_str(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _parse_optional_int(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _parse_github_timestamp(raw: object) -> dt.date | dt.datetime | None:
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


def _is_badge_url(url: str) -> bool:
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    if not host:
        return False
    return any(host == domain or host.endswith(f".{domain}") for domain in BADGE_DOMAINS)


def _strip_readme_title(readme_text: str) -> str:
    """Return README content after the leading title heading (if present)."""
    lines = readme_text.splitlines()
    if not lines:
        return ""
    first = lines[0].strip()
    if _ATX_HEADING_RE.match(first):
        return "\n".join(lines[1:]).lstrip()
    if len(lines) >= 2 and first and set(lines[1].strip()) in ({"="}, {"-"}):
        return "\n".join(lines[2:]).lstrip()
    return readme_text


def extract_readme_image_urls(
    readme_text: str,
    *,
    owner: str,
    repo: str,
    default_branch: str = "main",
    scan_chars: int = DEFAULT_README_IMAGE_SCAN_CHARS,
) -> list[str]:
    """Extract non-badge diagram/screenshot image URLs from the top of a README.

    Scans up to ``scan_chars`` characters after the README title for Markdown
    (``![alt](url)``) and HTML (``<img src="url">``) images, resolves relative
    paths against ``raw.githubusercontent.com/{owner}/{repo}/{default_branch}/``,
    and filters out common CI/status badge domains.
    """
    if not readme_text or scan_chars <= 0:
        return []

    window = _strip_readme_title(readme_text)[:scan_chars]
    raw_base = f"{GITHUB_RAW_CONTENT_URL}/{owner}/{repo}/{default_branch}/"

    candidates: list[tuple[int, str]] = []
    for match in _MD_IMAGE_RE.finditer(window):
        candidates.append((match.start(), match.group(1).strip()))
    for match in _HTML_IMAGE_RE.finditer(window):
        candidates.append((match.start(), match.group(1).strip()))
    candidates.sort(key=lambda item: item[0])

    resolved: list[str] = []
    seen: set[str] = set()
    for _, raw_url in candidates:
        if not raw_url or raw_url.startswith("data:"):
            continue
        parsed = urlparse(raw_url)
        if parsed.scheme in ("http", "https"):
            full_url = raw_url
        elif parsed.scheme:
            continue
        else:
            cleaned_rel = raw_url.lstrip("./") if raw_url.startswith("./") else raw_url.lstrip("/")
            full_url = urljoin(raw_base, cleaned_rel)

        if _is_badge_url(full_url):
            continue
        if full_url not in seen:
            seen.add(full_url)
            resolved.append(full_url)

    return resolved


def build_search_query(
    keyword: str | None = None,
    *,
    since_date: dt.date | None = None,
    created_within_days: int | None = None,
    language: str | None = None,
    utc_today: dt.date | None = None,
) -> str:
    """Build a GitHub ``/search/repositories`` ``q`` parameter string."""
    parts: list[str] = []
    if keyword is not None:
        cleaned = keyword.strip()
        if cleaned:
            parts.append(cleaned)

    if created_within_days is not None:
        if created_within_days < 0:
            raise ValueError(
                f"created_within_days must be non-negative, got {created_within_days}."
            )
        today = utc_today if utc_today is not None else dt.datetime.now(dt.UTC).date()
        cutoff = today - dt.timedelta(days=created_within_days)
        parts.append(f"created:>{cutoff.isoformat()}")
    elif since_date is not None:
        parts.append(f"created:>={since_date.isoformat()}")

    if language is not None:
        parts.append(f"language:{language}")

    if not parts:
        parts.append("stars:>0")

    return " ".join(parts)


@register_source("github")
class GitHubSource(DataSource):
    """Data source connector for GitHub's public REST API.

    Supports keyword search ranked by ``stargazers_count``, recency filtering
    via ``created_within_days`` or ``since``, direct numeric ``repo_id`` lookup,
    and optional README + diagram image extraction without requiring
    authentication by default.
    """

    name: ClassVar[str] = "github"

    def __init__(
        self,
        *,
        base_url: str = GITHUB_API_URL,
        token: str | None = None,
        client: HttpClient | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout: float | httpx.Timeout = 30.0,
        user_agent: str | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
        min_request_interval: float = DEFAULT_MIN_REQUEST_INTERVAL,
        rate_limiter: RateLimiter | None = None,
        default_limit: int = DEFAULT_LIMIT,
        include_readme: bool = False,
        text_page_size: int | None = None,
        page_separator: str | None = "\f",
        join_separator: str = "\n\n",
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty string.")
        if default_limit <= 0 or default_limit > MAX_LIMIT:
            raise ValueError(
                f"default_limit must be between 1 and {MAX_LIMIT}, got {default_limit}."
            )
        if text_page_size is not None and text_page_size <= 0:
            raise ValueError(f"text_page_size must be positive, got {text_page_size}.")
        if client is not None and (transport is not None or rate_limiter is not None):
            raise ValueError(
                "Provide either 'client' or ('transport' / 'rate_limiter'), not both."
            )

        resolved_token = token if token is not None else os.environ.get("GITHUB_TOKEN")
        cleaned_token = resolved_token.strip() if isinstance(resolved_token, str) else None
        if cleaned_token == "":
            cleaned_token = None

        self.base_url = base_url.strip().rstrip("/")
        self.token = cleaned_token
        self.default_limit = default_limit
        self.include_readme = include_readme
        self.text_page_size = text_page_size
        self.page_separator = page_separator
        self.join_separator = join_separator

        if client is not None:
            self._client = client
            self._owns_client = False
        else:
            headers: dict[str, str] = {"Accept": DEFAULT_ACCEPT_HEADER}
            if self.token is not None:
                headers["Authorization"] = f"Bearer {self.token}"

            limiter_kwargs: dict[str, Any] = (
                {"rate_limiter": rate_limiter}
                if rate_limiter is not None
                else {"min_request_interval": min_request_interval}
            )
            self._client = HttpClient(
                timeout=timeout,
                headers=headers,
                user_agent=user_agent,
                max_retries=max_retries,
                backoff_factor=backoff_factor,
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

    def _build_headers(self, accept: str = DEFAULT_ACCEPT_HEADER) -> dict[str, str]:
        headers = {"Accept": accept}
        if self.token is not None:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _get_json(self, url: str, *, params: Mapping[str, Any] | None = None) -> Any:
        try:
            return self._client.get_json(
                url,
                params=params,
                headers=self._build_headers(DEFAULT_ACCEPT_HEADER),
            )
        except SourceFetchError as exc:
            if exc.status_code == 403 and not isinstance(exc, RateLimitError):
                raise RateLimitError(
                    f"GitHub API rate limit or forbidden response (HTTP 403) at {url}.",
                    url=exc.url or url,
                    status_code=403,
                    attempts=exc.attempts,
                ) from exc
            raise

    def _fetch_readme(self, owner: str, repo: str) -> str | None:
        url = f"{self.base_url}/repos/{owner}/{repo}/readme"
        try:
            return self._client.get_text(
                url,
                headers=self._build_headers(README_RAW_ACCEPT_HEADER),
            )
        except SourceNotFoundError:
            return None
        except SourceFetchError as exc:
            if exc.status_code == 403 and not isinstance(exc, RateLimitError):
                raise RateLimitError(
                    f"GitHub API rate limit or forbidden response (HTTP 403) at {url}.",
                    url=exc.url or url,
                    status_code=403,
                    attempts=exc.attempts,
                ) from exc
            raise

    def _repo_to_document(
        self,
        item: Mapping[str, Any],
        *,
        paged: bool,
        include_authors: bool,
        include_readme: bool,
        text_page_size: int | None,
        page_separator: str | None,
        join_separator: str,
    ) -> GitHubDocument:
        raw_repo_id = _parse_optional_int(item.get("id"))
        full_name = _clean_optional_str(item.get("full_name")) or _clean_optional_str(
            item.get("name")
        )
        if not full_name:
            full_name = str(raw_repo_id) if raw_repo_id is not None else "unknown/repo"

        description = _clean_optional_str(item.get("description"))
        html_url = _clean_optional_str(item.get("html_url"))
        language = _clean_optional_str(item.get("language"))
        default_branch = _clean_optional_str(item.get("default_branch")) or "main"

        stargazers_count = _parse_optional_int(item.get("stargazers_count")) or 0
        forks_count = _parse_optional_int(item.get("forks_count")) or 0

        raw_topics = item.get("topics")
        topics = (
            [t.strip() for t in raw_topics if isinstance(t, str) and t.strip()]
            if isinstance(raw_topics, Sequence) and not isinstance(raw_topics, str | bytes)
            else []
        )

        created_at = _parse_github_timestamp(item.get("created_at"))
        pushed_at = _parse_github_timestamp(item.get("pushed_at"))
        updated_at = _parse_github_timestamp(item.get("updated_at"))

        authors: list[str] = []
        owner_login: str | None = None
        owner_obj = item.get("owner")
        if isinstance(owner_obj, Mapping):
            owner_login = _clean_optional_str(owner_obj.get("login"))
            if include_authors and owner_login:
                authors = [owner_login]

        readme_text: str | None = None
        image_urls: list[str] = []
        if include_readme and "/" in full_name:
            owner_part, repo_part = full_name.split("/", 1)
            readme_text = self._fetch_readme(owner_part, repo_part)
            if readme_text:
                image_urls = extract_readme_image_urls(
                    readme_text,
                    owner=owner_part,
                    repo=repo_part,
                    default_branch=default_branch,
                )

        raw_text = readme_text if readme_text is not None else description
        text_content = format_text(
            raw_text,
            paged=paged,
            page_size=text_page_size,
            page_separator=page_separator,
            join_separator=join_separator,
        )

        extra: dict[str, Any] = {
            "source": "github",
            "stargazers_count": stargazers_count,
            "forks_count": forks_count,
            "language": language,
            "topics": topics,
            "created_at": _clean_optional_str(item.get("created_at")),
            "pushed_at": _clean_optional_str(item.get("pushed_at")),
            "updated_at": _clean_optional_str(item.get("updated_at")),
            "default_branch": default_branch,
        }
        if include_readme:
            extra["image_urls"] = image_urls

        return GitHubDocument(
            id=full_name,
            source_id=str(raw_repo_id) if raw_repo_id is not None else None,
            repo_id=raw_repo_id,
            title=full_name,
            date=created_at,
            url=html_url,
            authors=authors,
            description=description,
            stargazers_count=stargazers_count,
            forks_count=forks_count,
            language=language,
            topics=topics,
            default_branch=default_branch,
            pushed_at=pushed_at,
            updated_at=updated_at,
            image_urls=image_urls,
            extra=extra,
            **text_content.as_dict(),
        )

    def get_by_id(
        self,
        repo_id: int,
        *,
        paged: bool = False,
        include_authors: bool = False,
        include_readme: bool | None = None,
        text_page_size: int | None = None,
        page_separator: str | None = None,
        join_separator: str | None = None,
    ) -> GitHubDocument:
        """Fetch a single GitHub repository by its numeric ``repo_id``."""
        if isinstance(repo_id, bool) or not isinstance(repo_id, int) or repo_id <= 0:
            raise ValueError(f"repo_id must be a positive integer, got {repo_id!r}.")

        url = f"{self.base_url}/repositories/{repo_id}"
        payload = self._get_json(url)
        if not isinstance(payload, Mapping):
            raise SourceFetchError(
                f"Expected JSON object from {url}, got {type(payload).__name__}.",
                url=url,
            )

        return self._repo_to_document(
            payload,
            paged=paged,
            include_authors=include_authors,
            include_readme=self.include_readme if include_readme is None else bool(include_readme),
            text_page_size=self.text_page_size if text_page_size is None else text_page_size,
            page_separator=self.page_separator if page_separator is None else page_separator,
            join_separator=self.join_separator if join_separator is None else join_separator,
        )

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
    ) -> Iterator[GitHubDocument]:
        """Stream GitHub repositories matching ``query`` ranked by stars.

        Args:
            query: Search keyword(s) for ``/search/repositories``.
            paged: When ``False`` (default), populate ``body`` and leave
                ``pages=None``. When ``True``, populate ``pages`` as
                ``list[str]`` and leave ``body=None``.
            since: Optional inclusive lower-bound creation date (``YYYY-MM-DD``
                or :class:`datetime.date`), appended as ``created:>={date}``.
            language: Optional programming language filter (e.g. ``"python"``),
                appended as ``language:<lang>``.
            limit: Maximum number of repositories to yield (capped at ``100``).
                ``0`` yields nothing without making HTTP requests.
            search: Optional search pattern. Used as the GitHub search keyword
                when ``query`` is ``None``, or applied client-side via
                :func:`~korpus.text.filter_documents_by_search` when ``query``
                is also provided.
            include_authors: When ``True``, populate ``Document.authors`` with
                the repository owner's login; when ``False`` (default), leave
                ``Document.authors`` empty.
            **kwargs: Optional source-specific parameters:
                ``repo_id`` (``int``), ``created_within_days`` (``int``),
                ``include_readme`` (``bool``), ``text_page_size`` (``int | None``),
                ``page_separator`` (``str | None``), ``join_separator`` (``str``).
        """
        self.validate_limit(limit)
        since_date = self.parse_since(since)
        normalized_language = self.normalize_language(language)

        if query is not None:
            if not isinstance(query, str):
                raise TypeError(f"query must be a str or None, got {type(query).__name__!r}.")
            cleaned_query: str | None = query.strip()
            if not cleaned_query:
                raise ValueError("query must not be blank when provided.")
        else:
            cleaned_query = None

        repo_id_raw: int | None = kwargs.pop("repo_id", None)
        created_within_days: int | None = kwargs.pop("created_within_days", None)
        if created_within_days is not None and (
            isinstance(created_within_days, bool)
            or not isinstance(created_within_days, int)
            or created_within_days < 0
        ):
            raise ValueError(
                f"created_within_days must be a non-negative int, got {created_within_days!r}."
            )

        include_readme = bool(kwargs.pop("include_readme", self.include_readme))
        text_page_size: int | None = kwargs.pop("text_page_size", self.text_page_size)
        if text_page_size is not None and text_page_size <= 0:
            raise ValueError(f"text_page_size must be positive, got {text_page_size}.")

        page_separator: str | None = kwargs.pop("page_separator", self.page_separator)
        join_separator: str = kwargs.pop("join_separator", self.join_separator)

        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise TypeError(f"Unexpected keyword argument(s) for GitHubSource.stream(): {unknown}")

        # Determine whether `search` acts as the native query or client-side filter.
        client_search: str | None = None
        if cleaned_query is None and search is not None:
            if not isinstance(search, str):
                raise TypeError(f"search must be a str or None, got {type(search).__name__!r}.")
            cleaned_search = search.strip()
            if not cleaned_search:
                raise ValueError("search must not be blank when provided.")
            native_keyword: str | None = cleaned_search
        else:
            native_keyword = cleaned_query
            client_search = search

        # Validate client-side search pattern eagerly even if limit == 0.
        filter_documents_by_search((), client_search, limit=limit)

        if limit == 0:
            return self.empty_stream()

        if repo_id_raw is not None:
            doc = self.get_by_id(
                repo_id_raw,
                paged=paged,
                include_authors=include_authors,
                include_readme=include_readme,
                text_page_size=text_page_size,
                page_separator=page_separator,
                join_separator=join_separator,
            )
            docs_iter: Iterator[GitHubDocument] = iter((doc,))
            return filter_documents_by_search(docs_iter, client_search, limit=limit)

        effective_limit = min(limit, MAX_LIMIT) if limit is not None else self.default_limit
        q = build_search_query(
            native_keyword,
            since_date=since_date,
            created_within_days=created_within_days,
            language=normalized_language,
        )

        def _fetch_and_yield() -> Iterator[GitHubDocument]:
            url = f"{self.base_url}/search/repositories"
            payload = self._get_json(
                url,
                params={
                    "q": q,
                    "sort": "stars",
                    "order": "desc",
                    "per_page": effective_limit,
                },
            )
            if not isinstance(payload, Mapping):
                raise SourceFetchError(
                    f"Expected JSON object from {url}, got {type(payload).__name__}.",
                    url=url,
                )
            items = payload.get("items")
            if not isinstance(items, Sequence) or isinstance(items, str | bytes):
                return

            for item in items[:effective_limit]:
                if isinstance(item, Mapping):
                    yield self._repo_to_document(
                        item,
                        paged=paged,
                        include_authors=include_authors,
                        include_readme=include_readme,
                        text_page_size=text_page_size,
                        page_separator=page_separator,
                        join_separator=join_separator,
                    )

        return filter_documents_by_search(_fetch_and_yield(), client_search, limit=limit)


__all__ = [
    "BADGE_DOMAINS",
    "DEFAULT_ACCEPT_HEADER",
    "DEFAULT_BACKOFF_FACTOR",
    "DEFAULT_CREATED_WITHIN_DAYS",
    "DEFAULT_LIMIT",
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_MIN_REQUEST_INTERVAL",
    "DEFAULT_README_IMAGE_SCAN_CHARS",
    "GITHUB_API_URL",
    "GITHUB_RAW_CONTENT_URL",
    "GitHubSource",
    "MAX_LIMIT",
    "README_RAW_ACCEPT_HEADER",
    "build_search_query",
    "extract_readme_image_urls",
]
