"""Stream a tiny sample of Wikipedia articles with zero disk downloads.

Examples:
    python examples/read_wikipedia.py
    python examples/read_wikipedia.py --source wikimedia --query "Thalamus" --limit 2
    python examples/read_wikipedia.py --source huggingface --language en --limit 2
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import korpus
from korpus.models import Document


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the Wikipedia streaming example."""
    parser = argparse.ArgumentParser(
        description="Stream a small sample of Wikipedia articles without downloading dumps."
    )
    parser.add_argument(
        "--source",
        choices=("wikimedia", "huggingface"),
        default="wikimedia",
        help="Registered korpus source to stream from (default: wikimedia).",
    )
    parser.add_argument(
        "--query",
        default=None,
        help="Optional search query (streams sequential articles when omitted).",
    )
    parser.add_argument(
        "--language",
        default="en",
        help="ISO language code for Wikipedia (default: en).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=2,
        help="Maximum number of Wikipedia articles to stream (default: 2).",
    )
    parser.add_argument(
        "--paged",
        action="store_true",
        help="Populate doc.pages instead of a single doc.body string.",
    )
    parser.add_argument(
        "--include-authors",
        action="store_true",
        help="Include contributor/author metadata when available.",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=600,
        help="Maximum characters of article text to print (0 for full text, default: 600).",
    )
    return parser


def stream_wikipedia_articles(
    *,
    source: str = "wikimedia",
    query: str | None = None,
    language: str | None = "en",
    limit: int = 2,
    paged: bool = False,
    include_authors: bool = False,
    source_kwargs: Mapping[str, Any] | None = None,
) -> Iterator[Document]:
    """Stream Wikipedia articles via :func:`korpus.stream`."""
    stream_kwargs: dict[str, Any] = {}
    if source == "huggingface":
        stream_kwargs["content_type"] = "wikipedia"

    return korpus.stream(
        source,
        query=query,
        paged=paged,
        language=language,
        limit=limit,
        include_authors=include_authors,
        source_kwargs=dict(source_kwargs) if source_kwargs is not None else None,
        **stream_kwargs,
    )


def _format_preview(doc: Document, *, max_chars: int) -> str:
    if doc.pages is not None:
        raw_text = "\n\n".join(doc.pages)
    elif doc.body is not None:
        raw_text = doc.body
    else:
        return "(no text available)"

    if max_chars > 0 and len(raw_text) > max_chars:
        return f"{raw_text[:max_chars].rstrip()}..."
    return raw_text


def main(
    argv: Sequence[str] | None = None,
    *,
    source_kwargs: Mapping[str, Any] | None = None,
) -> int:
    """CLI entrypoint for streaming and printing Wikipedia articles."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.limit < 0:
        parser.error("--limit must be a non-negative integer.")
    if args.max_chars < 0:
        parser.error("--max-chars must be a non-negative integer.")

    try:
        docs = stream_wikipedia_articles(
            source=args.source,
            query=args.query,
            language=args.language,
            limit=args.limit,
            paged=args.paged,
            include_authors=args.include_authors,
            source_kwargs=source_kwargs,
        )
        count = 0
        for idx, doc in enumerate(docs, start=1):
            count = idx
            print(f"[{idx}] {doc.title}")
            print(f"    id: {doc.id}")
            lang = getattr(doc, "language", None)
            if lang:
                print(f"    language: {lang}")
            if doc.url:
                print(f"    url: {doc.url}")
            if doc.date is not None:
                print(f"    date: {doc.date.isoformat()}")
            if doc.authors:
                print(f"    authors: {', '.join(doc.authors)}")
            print("    text:")
            print(_format_preview(doc, max_chars=args.max_chars))
            print()

        if count == 0:
            print("No Wikipedia articles found.")
    except korpus.KorpusError as exc:
        print(f"Error streaming Wikipedia articles: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
