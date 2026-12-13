"""Offline tests for runnable scripts in examples/ using mocked HTTP transports."""

from __future__ import annotations

import importlib.util
import json
import runpy
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest

import korpus.sources.huggingface as hf_mod
import korpus.sources.wikimedia as wiki_mod
from korpus.http import HttpClient

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"


def _load_example_module(filename: str) -> ModuleType:
    path = EXAMPLES_DIR / filename
    spec = importlib.util.spec_from_file_location(f"korpus_example_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _wikimedia_transport(requests_log: list[httpx.Request]) -> httpx.MockTransport:
    en_pages: list[dict[str, Any]] = [
        {
            "pageid": 101,
            "ns": 0,
            "title": "Thalamus",
            "extract": "The thalamus is a paired structure in the vertebrate brain.",
            "fullurl": "https://en.wikipedia.org/wiki/Thalamus",
            "revisions": [{"revid": 5001, "timestamp": "2024-03-01T10:00:00Z", "user": "Alice"}],
        },
        {
            "pageid": 102,
            "ns": 0,
            "title": "Hippocampus",
            "extract": "The hippocampus plays a major role in memory consolidation.",
            "fullurl": "https://en.wikipedia.org/wiki/Hippocampus",
            "revisions": [{"revid": 5002, "timestamp": "2024-03-02T11:00:00Z", "user": "Bob"}],
        },
        {
            "pageid": 103,
            "ns": 0,
            "title": "Cerebellum",
            "extract": "The cerebellum coordinates voluntary movement.",
            "fullurl": "https://en.wikipedia.org/wiki/Cerebellum",
            "revisions": [{"revid": 5003, "timestamp": "2024-03-03T12:00:00Z", "user": "Carol"}],
        },
    ]
    fr_pages: list[dict[str, Any]] = [
        {
            "pageid": 201,
            "ns": 0,
            "title": "Thalamus (anatomie)",
            "extract": "Premiere section.\fDeuxieme section.",
            "fullurl": "https://fr.wikipedia.org/wiki/Thalamus_(anatomie)",
            "revisions": [{"revid": 6001, "timestamp": "2024-04-01T08:00:00Z", "user": "Jean"}],
        },
        {
            "pageid": 202,
            "ns": 0,
            "title": "Cortex cerebral",
            "extract": "Le cortex cerebral est la couche externe.",
            "fullurl": "https://fr.wikipedia.org/wiki/Cortex_cerebral",
            "revisions": [{"revid": 6002, "timestamp": "2024-04-02T09:00:00Z", "user": "Marie"}],
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        requests_log.append(request)
        pool = fr_pages if request.url.host.startswith("fr.") else en_pages

        params = request.url.params
        if params.get("generator") == "search":
            query = (params.get("gsrsearch") or "").lower()
            matched = [
                page
                for page in pool
                if query in page["title"].lower() or query in page["extract"].lower()
            ]
            limit = int(params.get("gsrlimit", len(matched)))
        else:
            matched = pool
            limit = int(params.get("gaplimit", len(matched)))

        selected = matched[:limit]
        return httpx.Response(
            200,
            json={
                "batchcomplete": True,
                "query": {"pages": selected},
            },
        )

    return httpx.MockTransport(handler)


def _huggingface_transport(requests_log: list[httpx.Request]) -> httpx.MockTransport:
    wiki_rows = [
        {
            "row_idx": 0,
            "row": {
                "id": "12",
                "title": "Anarchism",
                "text": "Anarchism is a political philosophy.",
                "url": "https://en.wikipedia.org/wiki/Anarchism",
                "timestamp": "2024-01-10T09:00:00Z",
            },
        },
        {
            "row_idx": 1,
            "row": {
                "id": "25",
                "title": "Autism",
                "text": "Autism is a neurodevelopmental condition.",
                "url": "https://en.wikipedia.org/wiki/Autism",
                "timestamp": "2024-01-11T09:00:00Z",
            },
        },
        {
            "row_idx": 2,
            "row": {
                "id": "30",
                "title": "Albedo",
                "text": "Albedo is the measure of diffuse reflection.",
                "url": "https://en.wikipedia.org/wiki/Albedo",
                "timestamp": "2024-01-12T09:00:00Z",
            },
        },
    ]
    finepdfs_rows = [
        {
            "row_idx": 0,
            "row": {
                "id": "finepdfs-book-1",
                "title": "Foundations of Neural Systems",
                "pages": [
                    "Page 1: Introduction to neural circuits.",
                    "Page 2: Synaptic plasticity fundamentals.",
                    "Page 3: Hidden third page should not be printed.",
                    "Page 4: Hidden fourth page should not be printed.",
                ],
                "language": "eng_Latn",
                "url": "https://example.org/books/neural-systems.pdf",
                "authors": ["Dr. Ada Lovelace"],
            },
        },
        {
            "row_idx": 1,
            "row": {
                "id": "finepdfs-book-2",
                "title": "Second Book Should Not Appear",
                "pages": ["Book 2 Page 1"],
                "language": "eng_Latn",
            },
        },
    ]
    common_corpus_rows = [
        {
            "row_idx": 0,
            "row": {
                "id": "cc-book-1",
                "title": "Ethics of Open Knowledge",
                "text": (
                    "Common Corpus Page 1 on ethics.\f"
                    "Common Corpus Page 2 on public archives.\f"
                    "Common Corpus Page 3 should be omitted."
                ),
                "language": "en",
                "publisher": "Open Archive Press",
                "url": "https://example.org/common-corpus/cc-book-1",
            },
        }
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        requests_log.append(request)
        path = request.url.path
        params = request.url.params
        dataset = params.get("dataset")

        if path == "/splits":
            if dataset == "HuggingFaceFW/finepdfs":
                return httpx.Response(
                    200,
                    json={
                        "splits": [
                            {"dataset": dataset, "config": "eng_Latn", "split": "train"},
                            {"dataset": dataset, "config": "fra_Latn", "split": "train"},
                        ]
                    },
                )
            if dataset == "PleIAs/common_corpus":
                return httpx.Response(
                    200,
                    json={
                        "splits": [
                            {"dataset": dataset, "config": "default", "split": "train"},
                        ]
                    },
                )
            return httpx.Response(404, json={"error": f"Unknown dataset {dataset}"})

        if path in {"/rows", "/search"}:
            length = int(params.get("length", "20"))
            offset = int(params.get("offset", "0"))
            if dataset == "wikimedia/wikipedia":
                rows = wiki_rows[offset : offset + length]
                total = len(wiki_rows)
            elif dataset == "HuggingFaceFW/finepdfs":
                rows = finepdfs_rows[offset : offset + length]
                total = len(finepdfs_rows)
            elif dataset == "PleIAs/common_corpus":
                rows = common_corpus_rows[offset : offset + length]
                total = len(common_corpus_rows)
            else:
                return httpx.Response(404, json={"error": f"Unknown dataset {dataset}"})

            return httpx.Response(
                200,
                json={
                    "features": [],
                    "rows": rows,
                    "num_rows_total": total,
                },
            )

        return httpx.Response(404, json={"error": f"Unexpected path {path}"})

    return httpx.MockTransport(handler)


def _patch_http_client(
    monkeypatch: pytest.MonkeyPatch,
    module: Any,
    transport: httpx.MockTransport,
) -> None:
    def _mock_client_factory(*args: Any, **kwargs: Any) -> HttpClient:
        kwargs["transport"] = transport
        kwargs.pop("min_request_interval", None)
        kwargs.pop("requests_per_second", None)
        kwargs.pop("rate_limiter", None)
        kwargs["min_request_interval"] = 0.0
        return HttpClient(*args, **kwargs)

    monkeypatch.setattr(module, "HttpClient", _mock_client_factory)


def test_read_wikipedia_wikimedia_default_enforces_limit_2_and_zero_disk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    requests_log: list[httpx.Request] = []
    transport = _wikimedia_transport(requests_log)
    mod = _load_example_module("read_wikipedia.py")

    exit_code = mod.main(
        [],
        source_kwargs={"transport": transport, "min_request_interval": 0.0},
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "[1] Thalamus" in out
    assert "[2] Hippocampus" in out
    assert "Cerebellum" not in out
    assert len(requests_log) == 1
    assert requests_log[0].url.params["gaplimit"] == "2"
    assert list(tmp_path.iterdir()) == []


def test_read_wikipedia_wikimedia_query_language_paged_and_authors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    requests_log: list[httpx.Request] = []
    transport = _wikimedia_transport(requests_log)
    mod = _load_example_module("read_wikipedia.py")

    exit_code = mod.main(
        [
            "--source",
            "wikimedia",
            "--query",
            "Thalamus",
            "--language",
            "fr",
            "--limit",
            "1",
            "--paged",
            "--include-authors",
        ],
        source_kwargs={"transport": transport, "min_request_interval": 0.0},
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Thalamus (anatomie)" in out
    assert "authors: Jean" in out
    assert "Premiere section." in out
    assert "Deuxieme section." in out
    assert requests_log[0].url.host == "fr.wikipedia.org"
    assert requests_log[0].url.params["generator"] == "search"
    assert requests_log[0].url.params["gsrsearch"] == "Thalamus"
    assert list(tmp_path.iterdir()) == []


def test_read_wikipedia_huggingface_limit_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    requests_log: list[httpx.Request] = []
    transport = _huggingface_transport(requests_log)
    mod = _load_example_module("read_wikipedia.py")

    exit_code = mod.main(
        ["--source", "huggingface", "--language", "en", "--limit", "2"],
        source_kwargs={"transport": transport, "min_request_interval": 0.0},
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "[1] Anarchism" in out
    assert "[2] Autism" in out
    assert "Albedo" not in out
    assert len(requests_log) == 1
    assert requests_log[0].url.params["dataset"] == "wikimedia/wikipedia"
    assert requests_log[0].url.params["config"] == "20231101.en"
    assert requests_log[0].url.params["length"] == "2"
    assert list(tmp_path.iterdir()) == []


def test_read_book_pages_finepdfs_prints_1_book_and_2_pages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    requests_log: list[httpx.Request] = []
    transport = _huggingface_transport(requests_log)
    mod = _load_example_module("read_book_pages.py")

    exit_code = mod.main(
        [],
        source_kwargs={"transport": transport, "min_request_interval": 0.0},
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "[1] Foundations of Neural Systems" in out
    assert "showing 2 of 4 page(s):" in out
    assert "--- Page 1 ---" in out
    assert "Page 1: Introduction to neural circuits." in out
    assert "--- Page 2 ---" in out
    assert "Page 2: Synaptic plasticity fundamentals." in out
    assert "Page 3:" not in out
    assert "Page 4:" not in out
    assert "Second Book Should Not Appear" not in out
    assert [req.url.path for req in requests_log] == ["/splits", "/rows"]
    assert requests_log[1].url.params["config"] == "eng_Latn"
    assert requests_log[1].url.params["length"] == "1"
    assert list(tmp_path.iterdir()) == []


def test_read_book_pages_common_corpus_with_query(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    requests_log: list[httpx.Request] = []
    transport = _huggingface_transport(requests_log)
    mod = _load_example_module("read_book_pages.py")

    exit_code = mod.main(
        [
            "--collection",
            "common_corpus",
            "--language",
            "en",
            "--query",
            "ethics",
            "--max-pages",
            "2",
        ],
        source_kwargs={"transport": transport, "min_request_interval": 0.0},
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "[1] Ethics of Open Knowledge" in out
    assert "Common Corpus Page 1 on ethics." in out
    assert "Common Corpus Page 2 on public archives." in out
    assert "Common Corpus Page 3" not in out
    assert [req.url.path for req in requests_log] == ["/splits", "/search"]
    assert requests_log[1].url.params["dataset"] == "PleIAs/common_corpus"
    assert requests_log[1].url.params["query"] == "ethics"
    assert list(tmp_path.iterdir()) == []


def test_examples_run_as_cli_scripts_via_runpy_without_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    wiki_requests: list[httpx.Request] = []
    hf_requests: list[httpx.Request] = []
    _patch_http_client(monkeypatch, wiki_mod, _wikimedia_transport(wiki_requests))
    _patch_http_client(monkeypatch, hf_mod, _huggingface_transport(hf_requests))

    monkeypatch.setattr(sys, "argv", [str(EXAMPLES_DIR / "read_wikipedia.py")])
    with pytest.raises(SystemExit) as wiki_exit:
        runpy.run_path(str(EXAMPLES_DIR / "read_wikipedia.py"), run_name="__main__")
    assert wiki_exit.value.code == 0
    wiki_out = capsys.readouterr().out
    assert "[1] Thalamus" in wiki_out
    assert "[2] Hippocampus" in wiki_out

    monkeypatch.setattr(sys, "argv", [str(EXAMPLES_DIR / "read_book_pages.py")])
    with pytest.raises(SystemExit) as book_exit:
        runpy.run_path(str(EXAMPLES_DIR / "read_book_pages.py"), run_name="__main__")
    assert book_exit.value.code == 0
    book_out = capsys.readouterr().out
    assert "[1] Foundations of Neural Systems" in book_out
    assert "--- Page 1 ---" in book_out
    assert "--- Page 2 ---" in book_out
    assert "Page 3:" not in book_out
    assert list(tmp_path.iterdir()) == []


def test_examples_return_nonzero_on_korpus_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text=json.dumps({"error": "upstream failure"}))

    transport = httpx.MockTransport(failing_handler)
    wiki_mod_example = _load_example_module("read_wikipedia.py")
    book_mod_example = _load_example_module("read_book_pages.py")

    assert (
        wiki_mod_example.main(
            [],
            source_kwargs={
                "transport": transport,
                "min_request_interval": 0.0,
                "max_retries": 0,
            },
        )
        == 1
    )
    assert "Error streaming Wikipedia articles:" in capsys.readouterr().err

    assert (
        book_mod_example.main(
            [],
            source_kwargs={
                "transport": transport,
                "min_request_interval": 0.0,
                "max_retries": 0,
            },
        )
        == 1
    )
    assert "Error streaming book pages:" in capsys.readouterr().err
