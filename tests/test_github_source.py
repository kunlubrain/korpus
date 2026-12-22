"""Mocked unit tests for GitHubSource and GitHubDocument."""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

import httpx
import pytest

import korpus
from korpus.exceptions import RateLimitError, SourceNotFoundError
from korpus.models import GitHubDocument
from korpus.sources.github import (
    DEFAULT_LIMIT,
    DEFAULT_README_IMAGE_SCAN_CHARS,
    GitHubSource,
    build_search_query,
    extract_readme_image_urls,
)


def _sample_repo(
    *,
    repo_id: int = 123456,
    full_name: str = "octocat/hello-agent",
    description: str | None = "An AI agent framework.",
    stars: int = 4200,
    forks: int = 350,
    language: str | None = "Python",
    topics: list[str] | None = None,
    default_branch: str = "main",
) -> dict[str, Any]:
    return {
        "id": repo_id,
        "full_name": full_name,
        "name": full_name.split("/")[-1],
        "description": description,
        "html_url": f"https://github.com/{full_name}",
        "stargazers_count": stars,
        "forks_count": forks,
        "language": language,
        "topics": topics if topics is not None else ["ai", "agents"],
        "created_at": "2026-11-25T10:00:00Z",
        "pushed_at": "2026-12-20T12:00:00Z",
        "updated_at": "2026-12-21T08:30:00Z",
        "default_branch": default_branch,
        "owner": {"login": full_name.split("/")[0]},
    }


def test_build_search_query_with_recency_and_language() -> None:
    utc_today = dt.date(2026, 12, 22)
    q = build_search_query(
        "AI agent",
        created_within_days=30,
        language="python",
        utc_today=utc_today,
    )
    assert q == "AI agent created:>2026-11-22 language:python"

    q_since = build_search_query("llm", since_date=dt.date(2026, 1, 1))
    assert q_since == "llm created:>=2026-01-01"

    assert build_search_query() == "stars:>0"


def test_keyword_search_ranked_by_stars_and_schema_mapping() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        payload = {
            "total_count": 2,
            "items": [
                _sample_repo(repo_id=101, full_name="org/top-repo", stars=9000),
                _sample_repo(repo_id=102, full_name="org/second-repo", stars=1500),
            ],
        }
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    docs = list(
        korpus.stream(
            "github",
            "AI agent",
            language="Python",
            include_authors=True,
            source_kwargs={"transport": transport},
        )
    )

    assert len(captured) == 1
    req = captured[0]
    assert req.url.path == "/search/repositories"
    assert req.url.params["q"] == "AI agent language:python"
    assert req.url.params["sort"] == "stars"
    assert req.url.params["order"] == "desc"
    assert req.url.params["per_page"] == str(DEFAULT_LIMIT)
    assert req.headers["accept"] == "application/vnd.github+json"
    assert "user-agent" in req.headers
    assert "authorization" not in req.headers

    assert len(docs) == 2
    first = docs[0]
    assert isinstance(first, GitHubDocument)
    assert first.id == "org/top-repo"
    assert first.source_id == "101"
    assert first.repo_id == 101
    assert first.title == "org/top-repo"
    assert first.body == "An AI agent framework."
    assert first.pages is None
    assert first.url == "https://github.com/org/top-repo"
    assert first.authors == ["org"]
    assert first.stargazers_count == 9000
    assert first.forks_count == 350
    assert first.language == "Python"
    assert first.topics == ["ai", "agents"]
    assert first.extra["source"] == "github"
    assert first.extra["stargazers_count"] == 9000


def test_created_within_days_in_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FixedDateTime(dt.datetime):
        @classmethod
        def now(cls, tz: dt.tzinfo | None = None) -> _FixedDateTime:
            return cls(2026, 12, 22, 10, 0, 0, tzinfo=tz or dt.UTC)

    monkeypatch.setattr("korpus.sources.github.dt.datetime", _FixedDateTime)

    captured_q: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_q.append(request.url.params["q"])
        return httpx.Response(200, json={"items": [_sample_repo()]})

    with GitHubSource(transport=httpx.MockTransport(handler)) as source:
        docs = list(source.stream("AI", created_within_days=30, limit=5))

    assert len(docs) == 1
    assert captured_q == ["AI created:>2026-11-22"]


def test_repo_id_lookup_and_not_found() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/repositories/555":
            return httpx.Response(200, json=_sample_repo(repo_id=555, stars=7777))
        if request.url.path == "/repositories/999":
            return httpx.Response(404, json={"message": "Not Found"})
        return httpx.Response(500)

    with GitHubSource(transport=httpx.MockTransport(handler)) as source:
        docs = list(source.stream(repo_id=555))
        assert len(docs) == 1
        assert docs[0].repo_id == 555
        assert docs[0].stargazers_count == 7777

        with pytest.raises(SourceNotFoundError):
            source.get_by_id(999)


def test_readme_enrichment_and_image_extraction() -> None:
    readme_body = (
        "# Hello Agent\n\n"
        "![Build](https://img.shields.io/badge/build-passing-brightgreen)\n"
        "![Architecture](./docs/arch.png)\n"
        '<img src="assets/demo.gif" alt="Demo">\n'
        "![External](https://example.com/diagram.jpg)\n"
        + ("x" * (DEFAULT_README_IMAGE_SCAN_CHARS + 200))
        + "\n![TooLate](https://example.com/ignored.png)\n"
    )

    urls = extract_readme_image_urls(
        readme_body,
        owner="octocat",
        repo="hello-agent",
        default_branch="main",
    )
    assert urls == [
        "https://raw.githubusercontent.com/octocat/hello-agent/main/docs/arch.png",
        "https://raw.githubusercontent.com/octocat/hello-agent/main/assets/demo.gif",
        "https://example.com/diagram.jpg",
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/search/repositories":
            return httpx.Response(200, json={"items": [_sample_repo()]})
        if request.url.path == "/repos/octocat/hello-agent/readme":
            assert request.headers["accept"] == "application/vnd.github.raw+json"
            return httpx.Response(200, text=readme_body)
        return httpx.Response(404)

    with GitHubSource(transport=httpx.MockTransport(handler)) as source:
        docs = list(source.stream("hello", include_readme=True, paged=True))

    assert len(docs) == 1
    doc = docs[0]
    assert doc.body is None
    assert doc.pages is not None and len(doc.pages) == 1
    assert doc.image_urls == urls
    assert doc.extra["image_urls"] == urls


def test_rate_limit_403_and_429_and_optional_token() -> None:
    seen_auth: list[str | None] = []

    def handler_403(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization"))
        return httpx.Response(
            403,
            headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1700000000"},
            json={"message": "API rate limit exceeded"},
        )

    with (
        GitHubSource(
            token="ghp_testtoken",
            transport=httpx.MockTransport(handler_403),
        ) as source,
        pytest.raises(RateLimitError),
    ):
        list(source.stream("agent"))
    assert seen_auth == ["Bearer ghp_testtoken"]

    def handler_429(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": "0"},
            text=json.dumps({"message": "slow"}),
        )

    with (
        GitHubSource(
            max_retries=0,
            transport=httpx.MockTransport(handler_429),
        ) as source,
        pytest.raises(RateLimitError),
    ):
        list(source.stream("agent"))


def test_limit_zero_makes_no_requests() -> None:
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"items": []})

    with GitHubSource(transport=httpx.MockTransport(handler)) as source:
        assert list(source.stream("agent", limit=0)) == []
    assert not called
