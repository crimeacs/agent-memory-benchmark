"""Unit tests for ClaudeNoteMemoryProvider (zero live QMD/network calls)."""

from __future__ import annotations

import json
import types
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import pytest

from memory_bench.memory import REGISTRY, get_memory_provider
from memory_bench.memory.claude_note import (
    ClaudeNoteMemoryProvider,
    _env_bool,
    _env_float,
    _env_int,
    _sanitize_slug,
)
from memory_bench.models import Document


@dataclass
class _FakeHit:
    path: str
    score: float = 0.9


@dataclass
class _FakeResult:
    hits: list[_FakeHit]
    status: str = "hit"
    reason: str = ""
    engine: str = "cli"
    reranked: bool = False
    ms: int = 12


class _FakeSettings:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


def _make_fake_recall_module(hits_fn):
    mod = types.SimpleNamespace(
        __file__="/tmp/fake_claude_note/recall.py",
        Settings=_FakeSettings,
        recall=hits_fn,
    )
    return mod


def test_registry_and_metadata():
    assert "claude-note" in REGISTRY
    provider = get_memory_provider("claude-note")
    assert isinstance(provider, ClaudeNoteMemoryProvider)
    assert provider.name == "claude-note"
    assert provider.kind == "local"
    assert provider.provider == "claude-note"
    assert provider.variant == "local"
    assert provider.link == "https://github.com/crimeacs/claude-note"


def test_env_helpers_and_clamping(monkeypatch):
    monkeypatch.setenv("CN_TEST_BOOL", "false")
    assert _env_bool("CN_TEST_BOOL", True) is False
    monkeypatch.setenv("CN_TEST_INT", "99")
    assert _env_int("CN_TEST_INT", 1, 1, 2) == 2
    monkeypatch.setenv("CN_TEST_INT", "not-an-int")
    assert _env_int("CN_TEST_INT", 1, 1, 2) == 1
    monkeypatch.setenv("CN_TEST_FLOAT", "10.0")
    assert _env_float("CN_TEST_FLOAT", 0.0, 0.0, 0.5) == 0.5


def test_sanitize_slug():
    assert _sanitize_slug("alice") == "alice"
    assert _sanitize_slug("user@example.com").startswith("user_example_com_")
    assert _sanitize_slug("") == "default"
    assert _sanitize_slug(None) == "default"


def test_format_content_plain_messages_and_json():
    d_plain = Document(id="d1", content="PostgreSQL is the primary DB.", timestamp="2026-01-15")
    assert ClaudeNoteMemoryProvider._format_content(d_plain) == "[Date: 2026-01-15]\nPostgreSQL is the primary DB."

    d_msgs = Document(
        id="d2",
        content="",
        messages=[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
    )
    assert ClaudeNoteMemoryProvider._format_content(d_msgs) == "User: Hi\nAssistant: Hello"

    d_json = Document(
        id="d3",
        content=json.dumps([{"role": "user", "content": "Use Rust"}]),
        timestamp="2026-02-01",
    )
    assert ClaudeNoteMemoryProvider._format_content(d_json) == "[Date: 2026-02-01]\nUser: Use Rust"


def test_prepare_ingest_and_retrieve_per_user_isolation(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CLAUDE_NOTE_ENGINE", "cli")
    monkeypatch.setenv("CLAUDE_NOTE_VECTOR", "0")

    provider = ClaudeNoteMemoryProvider()
    provider.prepare(tmp_path / "store", reset=True)

    qmd_calls: list[tuple[str, ...]] = []

    def fake_run_qmd(*args, check=True):
        qmd_calls.append(args)
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    docs = [
        Document(id="b-db", content="Primary database is PostgreSQL.", user_id="alice", tags=["infra"]),
        Document(id="b-other", content="Secret note for Bob.", user_id="bob"),
    ]

    with patch.object(provider, "_run_qmd", side_effect=fake_run_qmd):
        provider.ingest(docs)

    # Collections added for both users, plus update (embed skipped because VECTOR=0).
    assert any(c[:2] == ("collection", "add") and "u_alice" in c for c in qmd_calls)
    assert any(c[:2] == ("collection", "add") and "u_bob" in c for c in qmd_calls)
    assert ("update",) in qmd_calls
    assert ("embed",) not in qmd_calls

    captured_settings = []

    def fake_recall(query, settings):
        captured_settings.append(settings)
        return _FakeResult(
            hits=[
                _FakeHit(path="qmd://u_alice/b-db.md", score=0.95),
                _FakeHit(path="qmd://u_bob/b-other.md", score=0.90),
            ],
            engine="cli",
        )

    fake_mod = _make_fake_recall_module(fake_recall)
    with (
        patch("memory_bench.memory.claude_note._ensure_claude_note", return_value=fake_mod),
        patch("memory_bench.memory.claude_note._find_qmd", return_value="/usr/local/bin/qmd"),
    ):
        found, raw = provider.retrieve("database", k=5, user_id="alice")

    # Cross-user document (bob) is strictly filtered out even if returned by backend.
    assert [d.id for d in found] == ["b-db"]
    assert found[0].source_ids == ["b-db"]
    assert captured_settings[0].collections == ["u_alice"]
    assert captured_settings[0].engine == "cli"
    assert raw is not None and raw["hits"] == 1

    # Unknown user returns empty cleanly without error.
    with (
        patch("memory_bench.memory.claude_note._ensure_claude_note", return_value=fake_mod),
        patch("memory_bench.memory.claude_note._find_qmd", return_value="/usr/local/bin/qmd"),
    ):
        empty, info = provider.retrieve("database", k=5, user_id="charlie")
    assert empty == []
    assert info["reason"] == "unknown_user_id"

    provider.cleanup()


def test_manifest_reload_supports_skip_ingest(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("CLAUDE_NOTE_ENGINE", "cli")
    monkeypatch.setenv("CLAUDE_NOTE_VECTOR", "0")

    store = tmp_path / "store"
    p1 = ClaudeNoteMemoryProvider()
    p1.prepare(store, reset=True)
    with patch.object(p1, "_run_qmd", return_value=types.SimpleNamespace(returncode=0)):
        p1.ingest([Document(id="note-1", content="Auth uses OAuth2.", user_id="u1")])

    # Simulate a second run with reset=False (--skip-ingest).
    p2 = ClaudeNoteMemoryProvider()
    p2.prepare(store, reset=False)

    fake_mod = _make_fake_recall_module(
        lambda q, s: _FakeResult(hits=[_FakeHit(path="qmd://u_u1/note-1.md", score=0.88)], engine="cli")
    )
    with (
        patch("memory_bench.memory.claude_note._ensure_claude_note", return_value=fake_mod),
        patch("memory_bench.memory.claude_note._find_qmd", return_value="/usr/local/bin/qmd"),
    ):
        found, _ = p2.retrieve("OAuth2", k=3, user_id="u1")

    assert [d.id for d in found] == ["note-1"]
    assert found[0].content == "Auth uses OAuth2."
    p2.cleanup()


def test_retrieve_before_ingest_raises(tmp_path: Path):
    provider = ClaudeNoteMemoryProvider()
    provider.prepare(tmp_path / "empty_store", reset=True)
    with pytest.raises(RuntimeError, match="No documents ingested"):
        provider.retrieve("anything")
    provider.cleanup()
