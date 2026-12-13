"""Stream a single book/PDF from HuggingFace and print only its first pages.

Examples:
    python examples/read_book_pages.py
    python examples/read_book_pages.py --collection finepdfs --language en --max-pages 2
    python examples/read_book_pages.py --collection common_corpus --query "philosophy" --max-pages 2
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import korpus
from korpus.models import Document


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the book-page streaming example."""
    parser = argparse.ArgumentParser(
        description=(
            "Stream 1 book/PDF from HuggingFace Datasets Server and print its first pages "
            "without downloading datasets to disk."
        )
    )
    parser.add_argument(
        "--collection",
        choices=("finepdfs", "common_corpus"),
        default="finepdfs",
        help="Book collection to stream from HuggingFace (default: finepdfs).",
    )
    parser.add_argument(
        "--language",
        default="en",
        help="ISO language code filter/config selector (default: en).",
    )
    parser.add_argument(
        "--query",
        default=None,
        help="Optional search query routed to Datasets Server /search.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1,
        help="Maximum number of books to stream (default: 1).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=2,
        help="Maximum number of pages to print per book (default: 2).",
    )
    parser.add_argument(
        "--text-page-size",
        type=int,
        default=None,
        help="Optional character limit per page when splitting unpaged text.",
    )
    parser.add_argument(
        "--include-authors",
        action="store_true",
        help="Include author metadata when available.",
    )
    return parser


def stream_book_pages(
    *,
    collection: str = "finepdfs",
    language: str | None = "en",
    query: str | None = None,
    limit: int = 1,
    text_page_size: int | None = None,
    include_authors: bool = False,
    source_kwargs: Mapping[str, Any] | None = None,
) -> Iterator[Document]:
    """Stream paged book documents from HuggingFace via :func:`korpus.stream`."""
    stream_kwargs: dict[str, Any] = {
        "content_type": "books",
        "collection": collection,
    }
    if text_page_size is not None:
        stream_kwargs["text_page_size"] = text_page_size

    return korpus.stream(
        "huggingface",
        query=query,
        paged=True,
        language=language,
        limit=limit,
        include_authors=include_authors,
        source_kwargs=dict(source_kwargs) if source_kwargs is not None else None,
        **stream_kwargs,
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    source_kwargs: Mapping[str, Any] | None = None,
) -> int:
    """CLI entrypoint for streaming books and printing their first N pages."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.limit < 0:
        parser.error("--limit must be a non-negative integer.")
    if args.max_pages < 0:
        parser.error("--max-pages must be a non-negative integer.")
    if args.text_page_size is not None and args.text_page_size <= 0:
        parser.error("--text-page-size must be a positive integer.")

    try:
        docs = stream_book_pages(
            collection=args.collection,
            language=args.language,
            query=args.query,
            limit=args.limit,
            text_page_size=args.text_page_size,
            include_authors=args.include_authors,
            source_kwargs=source_kwargs,
        )
        count = 0
        for idx, doc in enumerate(docs, start=1):
            count = idx
            print(f"[{idx}] {doc.title}")
            print(f"    id: {doc.id}")
            dataset = getattr(doc, "dataset", None)
            if dataset:
                print(f"    dataset: {dataset}")
            lang = getattr(doc, "language", None)
            if lang:
                print(f"    language: {lang}")
            if doc.url:
                print(f"    url: {doc.url}")
            if doc.authors:
                print(f"    authors: {', '.join(doc.authors)}")

            all_pages = doc.pages or []
            selected_pages = all_pages[: args.max_pages]
            if not selected_pages:
                print("    (no pages available)")
            else:
                print(f"    showing {len(selected_pages)} of {len(all_pages)} page(s):")
                for page_num, page_text in enumerate(selected_pages, start=1):
                    print(f"    --- Page {page_num} ---")
                    print(page_text)
            print()

        if count == 0:
            print("No books found.")
    except korpus.KorpusError as exc:
        print(f"Error streaming book pages: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
