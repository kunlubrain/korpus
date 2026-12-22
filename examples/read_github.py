"""Stream a tiny sample of GitHub repositories via korpus.

Examples:
    python examples/read_github.py
    python examples/read_github.py --query "AI agent" --created-within-days 30 --limit 3
    python examples/read_github.py --repo-id 552661142 --include-readme
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import korpus
from korpus.models import GitHubDocument


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the GitHub streaming example."""
    parser = argparse.ArgumentParser(
        description="Stream GitHub repositories ranked by stars without authentication."
    )
    parser.add_argument(
        "--query",
        default="AI agent",
        help="Search keyword(s) for GitHub repositories (default: 'AI agent').",
    )
    parser.add_argument(
        "--created-within-days",
        type=int,
        default=None,
        help="Optional recency filter in days (e.g. 30).",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Optional programming language filter (e.g. python).",
    )
    parser.add_argument(
        "--repo-id",
        type=int,
        default=None,
        help="Optional numeric GitHub repository ID for direct lookup.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=3,
        help="Maximum number of repositories to stream (default: 3).",
    )
    parser.add_argument(
        "--include-readme",
        action="store_true",
        help="Fetch raw READMEs and extract embedded diagram/screenshot image URLs.",
    )
    return parser


def stream_github_repos(
    *,
    query: str | None = "AI agent",
    created_within_days: int | None = None,
    language: str | None = None,
    repo_id: int | None = None,
    limit: int = 3,
    include_readme: bool = False,
    source_kwargs: Mapping[str, Any] | None = None,
) -> Iterator[GitHubDocument]:
    """Stream GitHub repositories via :func:`korpus.stream`."""
    stream_kwargs: dict[str, Any] = {"include_readme": include_readme}
    if created_within_days is not None:
        stream_kwargs["created_within_days"] = created_within_days
    if repo_id is not None:
        stream_kwargs["repo_id"] = repo_id

    return korpus.stream(  # type: ignore[return-value]
        "github",
        query=None if repo_id is not None else query,
        language=language,
        limit=limit,
        source_kwargs=dict(source_kwargs) if source_kwargs is not None else None,
        **stream_kwargs,
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    source_kwargs: Mapping[str, Any] | None = None,
) -> int:
    """CLI entrypoint for streaming and printing GitHub repositories."""
    parser = build_parser()
    args = parser.parse_args(argv)

    docs = list(
        stream_github_repos(
            query=args.query,
            created_within_days=args.created_within_days,
            language=args.language,
            repo_id=args.repo_id,
            limit=args.limit,
            include_readme=args.include_readme,
            source_kwargs=source_kwargs,
        )
    )
    for idx, doc in enumerate(docs, start=1):
        print(f"[{idx}] {doc.title} (id={doc.source_id}, stars={doc.stargazers_count})")
        print(f"    URL: {doc.url}")
        if doc.description:
            print(f"    Description: {doc.description}")
        if doc.image_urls:
            print(f"    Images: {', '.join(doc.image_urls)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
