"""claude-note memory provider for Agent Memory Benchmark.

Uses claude-note's local-first Markdown/Obsidian vault + QMD hybrid retrieval
pipeline (BM25-OR lexical ladder + local vector embeddings + Qwen3 reranking +
optional 2-hop entity-bridged recall).

Zero external cloud APIs or new Python dependencies are required in AMB:
`claude_note` is imported lazily from the active environment (or `CLAUDE_NOTE_REPO`),
and all benchmark state is isolated inside AMB's `store_dir`.

Environment variables:
    CLAUDE_NOTE_REPO            Optional path to a local claude-note checkout
    CLAUDE_NOTE_QMD_BIN         Explicit path to the `qmd` binary (default: auto-discover)
    CLAUDE_NOTE_QMD_SDK         Explicit path to QMD 2.8.3 SDK `dist/index.js`
    CLAUDE_NOTE_ENGINE          "auto" (default: warm server if available, else cli), "server", or "cli"
    CLAUDE_NOTE_VECTOR          "1" (default) or "0" to disable semantic vector lane
    CLAUDE_NOTE_RERANK          "1" (default) or "0" to disable local cross-encoder reranking
    CLAUDE_NOTE_HOPS            1 (default) or 2 for entity-bridged 2-hop retrieval
    CLAUDE_NOTE_RECENCY_BOOST   Float tie-breaker for newer/superseding notes (default: 0.0)
    CLAUDE_NOTE_BUDGET          Per-query wall-clock budget in seconds (default: 15.0)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from ..models import Document
from .base import MemoryProvider

_SAFE_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(lo, min(hi, int(raw.strip())))
    except ValueError:
        return default


def _env_float(name: str, default: float, lo: float, hi: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(lo, min(hi, float(raw.strip())))
    except ValueError:
        return default


def _sanitize_slug(value: str | None, fallback: str = "default") -> str:
    raw = (value or "").strip()
    if not raw:
        return fallback
    cleaned = _SAFE_SLUG_RE.sub("_", raw).strip("_")
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
    if not cleaned:
        return f"{fallback}_{digest}"
    if len(cleaned) > 40:
        cleaned = cleaned[:40]
    return f"{cleaned}_{digest}" if cleaned != raw else cleaned


def _ensure_claude_note():
    """Lazy-import `claude_note.recall`, optionally adding CLAUDE_NOTE_REPO to sys.path."""
    repo = os.environ.get("CLAUDE_NOTE_REPO", "").strip()
    if repo:
        src_dir = os.path.join(repo, "src")
        target = src_dir if os.path.isdir(src_dir) else repo
        if target not in sys.path:
            sys.path.insert(0, target)
    try:
        from claude_note import recall as cn_recall  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "claude-note is not installed. Install it (`uv tool install claude-note` / "
            "`pip install git+https://github.com/crimeacs/claude-note.git`) or set "
            "CLAUDE_NOTE_REPO=/path/to/claude-note."
        ) from exc
    return cn_recall


def _find_qmd() -> str:
    explicit = os.environ.get("CLAUDE_NOTE_QMD_BIN", "").strip()
    if explicit and os.path.isfile(explicit):
        return explicit
    found = shutil.which("qmd")
    if found:
        return found
    for candidate in (
        Path.home() / ".bun" / "bin" / "qmd",
        Path.home() / ".local" / "bin" / "qmd",
        Path("/opt/homebrew/bin/qmd"),
        Path("/usr/local/bin/qmd"),
    ):
        if candidate.is_file():
            return str(candidate)
    raise RuntimeError(
        "qmd binary not found. Install QMD (`bun install -g @tobilu/qmd`) or set CLAUDE_NOTE_QMD_BIN."
    )


def _find_qmd_sdk() -> Path | None:
    explicit = os.environ.get("CLAUDE_NOTE_QMD_SDK", "").strip()
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    for candidate in (
        Path.home() / ".local" / "share" / "qmd-2.8.3" / "node_modules" / "@tobilu" / "qmd" / "dist" / "index.js",
        Path.home() / ".bun" / "install" / "global" / "node_modules" / "@tobilu" / "qmd" / "dist" / "index.js",
    ):
        if candidate.is_file():
            return candidate
    return None


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_health(url: str, timeout: float = 60.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=2.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.25)
    return False


class ClaudeNoteMemoryProvider(MemoryProvider):
    name = "claude-note"
    description = (
        "claude-note: local-first Markdown/Obsidian memory engine with hybrid BM25-OR, "
        "local vector search, Qwen3 reranking, and optional 2-hop entity-bridged recall via QMD."
    )
    kind = "local"
    provider = "claude-note"
    variant = "local"
    link = "https://github.com/crimeacs/claude-note"
    concurrency = 1

    def __init__(self) -> None:
        self._store_dir: Path | None = None
        self._owns_tempdir = False
        self._index_name: str = ""
        self._qmd_env: dict[str, str] = {}
        self._collections: set[str] = set()
        self._docs_by_relpath: dict[str, Document] = {}
        self._docs_by_id: dict[str, Document] = {}
        self._server_proc: subprocess.Popen | None = None
        self._server_url: str | None = None
        self._engine_mode = os.environ.get("CLAUDE_NOTE_ENGINE", "auto").strip().lower() or "auto"
        self._use_vector = _env_bool("CLAUDE_NOTE_VECTOR", True)
        self._use_rerank = _env_bool("CLAUDE_NOTE_RERANK", True)
        self._hops = _env_int("CLAUDE_NOTE_HOPS", 1, 1, 2)
        self._recency_boost = _env_float("CLAUDE_NOTE_RECENCY_BOOST", 0.0, 0.0, 0.5)
        self._budget = _env_float("CLAUDE_NOTE_BUDGET", 15.0, 1.0, 120.0)
        self._dream_enabled = _env_bool("CLAUDE_NOTE_DREAM", False)
        self._dream_llm = _env_bool("CLAUDE_NOTE_DREAM_LLM", False)
        self._dream_model = os.environ.get("CLAUDE_NOTE_DREAM_MODEL", "haiku").strip() or "haiku"
        self._dream_extra = _env_int("CLAUDE_NOTE_DREAM_EXTRA", 4, 0, 8)
        self._dream_by_col: dict[str, list] = {}

    def prepare(
        self,
        store_dir: Path,
        unit_ids: set[str] | None = None,
        reset: bool = True,
    ) -> None:
        self._stop_server()
        self._store_dir = Path(store_dir)
        self._owns_tempdir = False
        if reset and self._store_dir.exists():
            shutil.rmtree(self._store_dir)
        self._store_dir.mkdir(parents=True, exist_ok=True)
        self._init_isolated_paths()
        if not reset:
            self._load_manifest()

    def _ensure_store(self) -> Path:
        if self._store_dir is None:
            self._store_dir = Path(tempfile.mkdtemp(prefix="amb_claude_note_"))
            self._owns_tempdir = True
            self._init_isolated_paths()
        return self._store_dir

    def _init_isolated_paths(self) -> None:
        assert self._store_dir is not None
        self._vault_dir = self._store_dir / "vault"
        self._vault_dir.mkdir(parents=True, exist_ok=True)

        # Isolate QMD config and SQLite index inside store_dir while symlinking
        # the shared local GGUF model cache (~/.cache/qmd/models) so models are
        # never re-downloaded and personal indexes are never touched.
        self._xdg_config = self._store_dir / "xdg_config"
        self._xdg_cache = self._store_dir / "xdg_cache"
        (self._xdg_config / "qmd").mkdir(parents=True, exist_ok=True)
        (self._xdg_cache / "qmd").mkdir(parents=True, exist_ok=True)

        host_models = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "qmd" / "models"
        local_models = self._xdg_cache / "qmd" / "models"
        if host_models.exists() and not local_models.exists():
            try:
                local_models.symlink_to(host_models)
            except OSError:
                pass

        digest = hashlib.sha1(str(self._store_dir.resolve()).encode("utf-8")).hexdigest()[:10]
        self._index_name = f"amb_cn_{digest}"
        self._qmd_env = {
            **os.environ,
            "XDG_CONFIG_HOME": str(self._xdg_config),
            "XDG_CACHE_HOME": str(self._xdg_cache),
        }
        self._collections = set()
        self._docs_by_relpath = {}
        self._docs_by_id = {}

    @staticmethod
    def _collection_for(user_id: str | None) -> str:
        return f"u_{_sanitize_slug(user_id, fallback='default')}"

    @staticmethod
    def _format_content(doc: Document) -> str:
        """Render a Document as clean text, preserving structured turns and timestamps."""
        messages = doc.messages
        if not messages and doc.content.strip().startswith("["):
            try:
                parsed = json.loads(doc.content)
                if isinstance(parsed, list) and all(isinstance(m, dict) for m in parsed):
                    messages = parsed
            except (json.JSONDecodeError, TypeError):
                pass

        body = doc.content
        if messages and isinstance(messages, list):
            parts = []
            for msg in messages:
                if not isinstance(msg, dict):
                    continue
                role = str(msg.get("speaker") or msg.get("role") or "user").strip()
                if role.lower() in {"user", "assistant", "system"}:
                    role = role.capitalize()
                content = str(msg.get("text") or msg.get("content") or "").strip()
                caption = str(msg.get("blip_caption") or "").strip()
                if caption:
                    content = f"{content} [Image: {caption}]".strip()
                if content:
                    parts.append(f"{role}: {content}")
            if parts:
                body = "\n".join(parts)

        if doc.timestamp:
            return f"[Date: {doc.timestamp}]\n{body}"
        return body

    @staticmethod
    def _render_markdown(doc: Document, body: str) -> str:
        """Render an atomic claude-note Markdown note with YAML frontmatter."""
        lines = [
            "---",
            "type: reference",
            f"id: {json.dumps(doc.id)}",
        ]
        if doc.user_id is not None:
            lines.append(f"user_id: {json.dumps(doc.user_id)}")
        if doc.timestamp:
            lines.append(f"date: {json.dumps(doc.timestamp)}")
        if doc.tags:
            lines.append(f"tags: {json.dumps(list(doc.tags))}")
        lines.extend(["---", "", f"# {doc.id}", "", body, ""])
        return "\n".join(lines)

    def _manifest_path(self) -> Path:
        return self._ensure_store() / "manifest.json"

    def _save_manifest(self) -> None:
        payload = {
            "collections": sorted(self._collections),
            "docs": {
                rel: {
                    "id": d.id,
                    "content": d.content,
                    "user_id": d.user_id,
                    "timestamp": d.timestamp,
                    "tags": d.tags,
                }
                for rel, d in self._docs_by_relpath.items()
            },
        }
        self._manifest_path().write_text(json.dumps(payload), encoding="utf-8")

    def _load_manifest(self) -> None:
        mp = self._manifest_path()
        if not mp.is_file():
            return
        try:
            payload = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            return
        self._collections = set(payload.get("collections", []))
        self._docs_by_relpath = {}
        self._docs_by_id = {}
        for rel, item in (payload.get("docs") or {}).items():
            doc = Document(
                id=item["id"],
                content=item["content"],
                user_id=item.get("user_id"),
                timestamp=item.get("timestamp"),
                tags=item.get("tags"),
                source_ids=[item["id"]],
            )
            self._docs_by_relpath[rel] = doc
            self._docs_by_id[doc.id] = doc

    def _run_qmd(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        qmd = _find_qmd()
        return subprocess.run(
            [qmd, "--index", self._index_name, *args],
            env=self._qmd_env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=check,
        )

    def _start_server(self) -> str | None:
        if self._engine_mode == "cli":
            return None
        if self._server_proc is not None and self._server_proc.poll() is None and self._server_url:
            return self._server_url

        cn_recall = _ensure_claude_note()
        server_script = Path(cn_recall.__file__).resolve().parent / "recall_server.mjs"
        node = shutil.which("node")
        sdk = _find_qmd_sdk()
        db_path = self._xdg_cache / "qmd" / f"{self._index_name}.sqlite"
        yml_path = self._xdg_config / "qmd" / f"{self._index_name}.yml"

        if not (node and sdk and server_script.is_file() and db_path.is_file() and yml_path.is_file()):
            if self._engine_mode == "server":
                raise RuntimeError(
                    "CLAUDE_NOTE_ENGINE=server requested, but node, QMD 2.8.3 SDK, "
                    "recall_server.mjs, or index files are missing."
                )
            return None

        port = _pick_free_port()
        srv_env = {
            **self._qmd_env,
            "CLAUDE_NOTE_INDEX_ID": self._index_name,
            "CLAUDE_NOTE_RECALL_STARTUP_MS": "60000",
        }
        self._server_proc = subprocess.Popen(
            [node, str(server_script), str(sdk), str(port), str(db_path), str(yml_path)],
            env=srv_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        url = f"http://127.0.0.1:{port}"
        if _wait_for_health(url, timeout=60.0):
            self._server_url = url
            return url

        self._stop_server()
        if self._engine_mode == "server":
            raise RuntimeError("claude-note recall_server.mjs failed to become healthy within 60s")
        return None

    def _stop_server(self) -> None:
        proc = self._server_proc
        self._server_proc = None
        self._server_url = None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()

    def ingest(self, documents: list[Document]) -> None:
        if not documents:
            return
        self._ensure_store()
        self._stop_server()

        new_collections: dict[str, Path] = {}
        for idx, doc in enumerate(documents):
            col = self._collection_for(doc.user_id)
            col_dir = self._vault_dir / col
            col_dir.mkdir(parents=True, exist_ok=True)
            if col not in self._collections:
                new_collections[col] = col_dir

            file_stem = _sanitize_slug(doc.id, fallback=f"doc_{idx}")
            filename = f"{file_stem}.md"
            rel_key = f"{col}/{filename}"
            body = self._format_content(doc)
            (col_dir / filename).write_text(self._render_markdown(doc, body), encoding="utf-8")

            stored = Document(
                id=doc.id,
                content=body,
                user_id=doc.user_id,
                timestamp=doc.timestamp,
                tags=doc.tags,
                source_ids=[doc.id],
            )
            self._docs_by_relpath[rel_key] = stored
            self._docs_by_id[doc.id] = stored

        for col, col_dir in new_collections.items():
            self._run_qmd("collection", "add", str(col_dir), "--name", col)
            self._collections.add(col)

        self._run_qmd("update")
        if self._use_vector:
            self._embed_resumable()

        if self._dream_enabled:
            self._run_dream_pass()

        self._save_manifest()

    def _embed_resumable(self, max_passes: int = 10) -> None:
        """Run `qmd embed` in bounded passes to handle QMD's 30-min session timeout on large corpora."""
        import sqlite3

        db_path = self._xdg_cache / "qmd" / f"{self._index_name}.sqlite"
        for _ in range(max_passes):
            if db_path.is_file():
                try:
                    con = sqlite3.connect(db_path)
                    tot = con.execute("SELECT count(distinct hash) FROM documents WHERE active=1").fetchone()[0]
                    emb = con.execute("SELECT count(distinct hash) FROM content_vectors").fetchone()[0]
                    con.close()
                    if tot > 0 and emb >= tot:
                        return
                except Exception:
                    pass
            res = self._run_qmd("embed", check=False)
            if res.returncode == 0 and not db_path.is_file():
                return

    def _run_dream_pass(self) -> None:
        """Run `claude_note.dream` per user collection to build `_profile.md` & `_ledger.md`."""
        _ensure_claude_note()
        from claude_note import dream as cn_dream  # type: ignore[import-not-found]

        self._dream_by_col = {}
        for col in sorted(self._collections):
            col_dir = self._vault_dir / col
            if not col_dir.is_dir():
                continue
            cn_dream.dream_directory(
                col_dir,
                use_llm=self._dream_llm,
                model=self._dream_model,
            )
            sessions = cn_dream.load_sessions_from_dir(col_dir)
            cache_p = col_dir / cn_dream.CACHE_FILENAME
            cache = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.is_file() else {}
            sums = []
            for s in sessions:
                entry = cache.get(s.sha256)
                if isinstance(entry, dict):
                    sums.append(cn_dream.DreamSummary(s.session_id, s.date, list(entry.get("facts") or []), list(entry.get("preferences") or [])))
                else:
                    sums.append(cn_dream.distill_deterministic(s))
            self._dream_by_col[col] = sums

    def _resolve_hit_document(self, hit_path: str, collection: str | None) -> Document | None:
        # QMD URIs look like `qmd://<collection>/<filename>.md` or relative/absolute paths.
        cleaned = (hit_path or "").strip()
        if cleaned.startswith("qmd://"):
            rel = cleaned[len("qmd://"):]
            if rel in self._docs_by_relpath:
                return self._docs_by_relpath[rel]

        name = Path(cleaned).name
        if collection:
            rel = f"{collection}/{name}"
            if rel in self._docs_by_relpath:
                return self._docs_by_relpath[rel]

        for rel, doc in self._docs_by_relpath.items():
            if rel.endswith(f"/{name}"):
                return doc

        stem = Path(cleaned).stem
        return self._docs_by_id.get(stem)

    def retrieve(
        self,
        query: str,
        k: int = 10,
        user_id: str | None = None,
        query_timestamp: str | None = None,
    ) -> tuple[list[Document], dict | None]:
        if not self._docs_by_relpath:
            self._load_manifest()
        if not self._docs_by_relpath:
            raise RuntimeError("No documents ingested yet")

        cn_recall = _ensure_claude_note()
        server_url = self._start_server()
        col = self._collection_for(user_id) if user_id is not None else None
        collections = [col] if col and col in self._collections else sorted(self._collections)
        if user_id is not None and col not in self._collections:
            return [], {"engine": "none", "hits": 0, "reason": "unknown_user_id"}

        settings = cn_recall.Settings(
            enabled=True,
            collections=collections,
            inject=max(k, 1),
            search_n=max(k * 2, 20),
            timeout=self._budget,
            budget=self._budget,
            min_prompt=1,
            index=self._index_name,
            skip_paths=[r"/_profile\.md$", r"/_ledger\.md$", r"/_timeline\.md$"],
            single_term_fallback=True,
            engine="server" if server_url else "cli",
            server_url=server_url or "http://127.0.0.1:8182",
            vector=self._use_vector and bool(server_url),
            rerank=self._use_rerank and bool(server_url),
            rerank_top=max(k + 4, 12),
            hops=self._hops if server_url else 1,
            recency_boost=self._recency_boost,
            log=False,
            qmd=_find_qmd() if not server_url else "",
        )

        # Ensure CLI fallback inherits our isolated XDG_CONFIG_HOME / XDG_CACHE_HOME.
        prev_cfg = os.environ.get("XDG_CONFIG_HOME")
        prev_cache = os.environ.get("XDG_CACHE_HOME")
        try:
            os.environ["XDG_CONFIG_HOME"] = str(self._xdg_config)
            os.environ["XDG_CACHE_HOME"] = str(self._xdg_cache)
            result = cn_recall.recall(query, settings)
        finally:
            if prev_cfg is None:
                os.environ.pop("XDG_CONFIG_HOME", None)
            else:
                os.environ["XDG_CONFIG_HOME"] = prev_cfg
            if prev_cache is None:
                os.environ.pop("XDG_CACHE_HOME", None)
            else:
                os.environ["XDG_CACHE_HOME"] = prev_cache

        hits = getattr(result, "hits", []) or []
        docs: list[Document] = []
        seen_ids: set[str] = set()
        scores: list[dict] = []
        for hit in hits:
            doc = self._resolve_hit_document(getattr(hit, "path", ""), col)
            if doc is None or doc.id in seen_ids:
                continue
            if user_id is not None and doc.user_id is not None and doc.user_id != user_id:
                continue
            seen_ids.add(doc.id)
            docs.append(doc)
            scores.append({"id": doc.id, "score": getattr(hit, "score", 0.0)})
            if len(docs) >= k:
                break

        # Optional v2.6.1 Dreaming augmentation: prepend distilled _profile/_ledger
        # and expand verbatim hits via `dream_expand_sessions()`.
        if self._dream_enabled and col and col in self._dream_by_col:
            from claude_note import dream as cn_dream  # type: ignore[import-not-found]

            sums = self._dream_by_col[col]
            if self._dream_extra > 0:
                extra_stems = cn_dream.dream_expand_sessions(
                    query, sums, [_sanitize_slug(d.id) for d in docs], max_extra=self._dream_extra
                )
                for stem in extra_stems:
                    rel = f"{col}/{stem}.md"
                    extra_doc = self._docs_by_relpath.get(rel)
                    if extra_doc and extra_doc.id not in seen_ids:
                        seen_ids.add(extra_doc.id)
                        docs.append(extra_doc)

            # Sort verbatim docs chronologically, then prepend the distilled dream ledger
            docs.sort(key=lambda d: (d.timestamp or "9999-99-99", d.id))
            prof_p = self._vault_dir / col / cn_dream.PROFILE_FILENAME
            ledg_p = self._vault_dir / col / cn_dream.LEDGER_FILENAME
            dream_parts = []
            if prof_p.is_file():
                dream_parts.append(prof_p.read_text(encoding="utf-8").strip())
            if ledg_p.is_file():
                dream_parts.append(ledg_p.read_text(encoding="utf-8").strip())
            if dream_parts:
                docs.insert(0, Document(
                    id=f"__dream_{col}__",
                    content="\n\n".join(dream_parts),
                    user_id=user_id,
                    source_ids=[],
                ))

        raw = {
            "engine": getattr(result, "engine", settings.engine),
            "status": getattr(result, "status", ""),
            "reason": getattr(result, "reason", ""),
            "reranked": getattr(result, "reranked", False),
            "ms": getattr(result, "ms", 0),
            "collections": collections,
            "hits": len(docs),
            "scores": scores,
        }
        return docs, raw

    def cleanup(self) -> None:
        self._stop_server()
        if self._owns_tempdir and self._store_dir and self._store_dir.exists():
            shutil.rmtree(self._store_dir, ignore_errors=True)
            self._store_dir = None
            self._owns_tempdir = False
