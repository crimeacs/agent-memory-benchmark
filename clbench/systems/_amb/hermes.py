"""AMB's Hermes arms for CL-Bench: the Hermes agent (NousResearch/hermes-agent) answering the
questions, with five memory set-ups that differ only in what carries over between questions.

- ``amb_hermes_none``      nothing: a fresh Hermes home for every question
- ``amb_hermes_rawlog``    the home (its ``state.db``) persists; ``session_search`` on, plus the
                           raw-log instruction (``RAWLOG_PROMPT``) as ``agent.system_prompt``
- ``amb_hermes_default``   Hermes as shipped: the home persists; built-in memory (MEMORY.md /
                           USER.md) and ``session_search`` on; no instruction
- ``amb_hermes_inject``    Hindsight plugin, auto-retain + recall on the current message, tools hidden
- ``amb_hermes_hybrid``    Hindsight plugin, auto-retain + recall on the current message, its tools
- ``amb_hermes_rawlog_log`` Hatchery's published CL-Bench raw log (benchmarks/cl-bench/sessions_sidecar.ts, mode
                           "log"): every finished question stored verbatim (prompt, action JSON, ``FEEDBACK:``
                           observations), read with its four tools (sessions_list/search/read/query), served by
                           amb-hermes ``log_mcp.py --kind sessions``; its prompt and memory-status line; a fresh
                           home per question and no task tools (only the ``log`` MCP toolset)

Everything else is the same in every arm, and the same as the Claude Code arms: CL-Bench's
prompt and JSON action protocol (the agent never touches the database itself: it answers
QUERY/ANSWER and CL-Bench runs the SQL), one fresh session per question, the next step of a
question resumed in that session, and — in every arm that keeps memory — the result told in one
line at the end, as `amb_claude_stock` does. No prompt about memory is added, except rawlog's.

Hermes runs on the host, headless (``hermes -z``), in a throwaway ``HERMES_HOME`` (never
~/.hermes), with no task tools: only the ``memory`` toolset, which carries whatever memory tool the arm
has (none for ``none`` and ``inject``), plus ``session_search`` for ``rawlog`` and ``default``. (``-t`` cannot be
left empty: that means *all* toolsets.) Its dependency environment
is shared from one cached template home, so a new home costs seconds, not a reinstall.

Env:
  CLB_HERMES_MODEL      gpt-6-luna (provider openai-codex, the Codex login imported like
                        `modes/hermes.py`) or claude-haiku-5-5 (provider anthropic, auth from
                        CLAUDE_CODE_OAUTH_TOKEN or ANTHROPIC_API_KEY)
  CLB_HERMES_REASONING  high
  CLB_HERMES_PLUGIN_DIR the Hindsight plugin to install (default ~/.hermes/plugins/hindsight)
  HINDSIGHT_HTTP_URL / HINDSIGHT_HTTP_KEY  the server the Hindsight arms use
  HERMES_AGENT_DIR / HERMES_PYTHON         Hermes' checkout / interpreter (for the Codex import)
  CLB_HERMES_KEEP_HOMES                    set: keep every home (state.db, logs) for inspection
  CLB_TOOL_SEARCH       Hermes tools.tool_search.enabled (e.g. "off": every tool shown up front, as Hatchery's
                        loop does); unset = Hermes' default, as the earlier runs
  CLB_MEMORY_STATUS     set: amb_hermes_hybrid also gets the raw log's first-turn memory-status line, with
                        Hindsight's wording (``HS_STATUS``); unset = none, as the earlier runs
  CLB_LOG_MCP / CLB_LOG_PYTHON  rawlog_log: the log server (default ~/dev/amb-hermes/dolphinbench/harness/log_mcp.py)
                        and an interpreter with mcp 1.x to run it (default: `uv run --with mcp==1.30.0 python`)
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import httpx

from src.interface import ContinualLearningSystem, Observation, Query, Response, observation_marks_instance_complete
from src.registry import register_system
from src.systems.claude.system import _parse_action_text
from src.systems.utils.structured_output import schema_to_prompt_instruction
from src.usage import build_usage_event

logger = logging.getLogger(__name__)

# The same one line the Claude Code arms send (`_amb.STOCK_TURN`).
STOCK_TURN = "That question is over. Result: {feedback}"

# $ per 1M tokens, from models.dev (the catalog Hermes itself caches as models_dev_cache.json),
# first-party entries `openai/gpt-6-luna` and `anthropic/claude-haiku-5-5`, read 2026-12-03.
# ponytail: base tier only; gpt-6-luna doubles above 272k context, haiku-5-5 x5 above 100k —
# a CL-Bench session stays far below both. Add the tiers if a session ever gets near them.
PRICES = {
    "gpt-6-luna": {"input": 0.10, "cache_read": 0.01, "cache_write": 0.125, "output": 0.50},
    "claude-haiku-5-5": {"input": 0.10, "cache_read": 0.01, "cache_write": 0.125, "output": 0.50},
}
PRICING_SOURCE = "models.dev 2026-12-03 (base tier)"

TEMPLATE = Path(os.environ.get("CLB_HERMES_TEMPLATE") or Path.home() / ".cache" / "amb" / "hermes-template")
_TEMPLATES_READY: set[Path] = set()
_KEEP_HOMES = bool(os.environ.get("CLB_HERMES_KEEP_HOMES"))  # keep each home (state.db, logs) to inspect
_HINDSIGHT_TOOL_PREFIX = "hindsight_"
DEFER = ["computer_use", "image_generate", "todo_list", "process_manage", "cronjob_manage", "browser_vault",
         "text_to_speech", "manage_connections", "drive_preview", "gui_tour", "desktop_preview", "annotate_preview",
         "manage_catalog", "show_tip", "desktop_project", "close_terminal", "set_theme", "read_terminal",
         "read_window_below", "focus_pane"]
_MEMORY_TOOLS = ("session_search", "memory")


def _is_memory_tool(name: str) -> bool:
    return name in _MEMORY_TOOLS or name.startswith((_HINDSIGHT_TOOL_PREFIX, "mcp__log__"))


def _hermes_bin() -> str:
    return os.environ.get("HERMES_BIN", "hermes")


def _hermes_python(agent_dir: str) -> str:
    """The interpreter Hermes' own launcher execs (its first `exec <python>` line)."""
    if p := os.environ.get("HERMES_PYTHON"):
        return p
    for line in (Path(agent_dir) / ".hermes" / "bin" / "hermes").read_text().splitlines():
        if line.startswith("exec "):
            return line.split()[1]
    raise RuntimeError("cannot find Hermes' interpreter; set HERMES_PYTHON")


class _HermesArm(ContinualLearningSystem):
    key_env = ""  # env var holding this arm's own Hindsight API key, if any
    supports_baseline = False  # every arm is compared with amb_hermes_none, run as its own arm
    # `memory` is the toolset Hermes' memory comes through: the built-in tool when built-in
    # memory is on, a memory plugin's tools when one is selected, nothing otherwise
    toolsets: tuple[str, ...] = ("memory",)
    builtin_memory = False
    hindsight: Optional[dict] = None  # plugin config on top of the server/bank; None = no plugin
    fresh_home_each_question = False
    feedback_turn = True
    system_prompt = ""  # Hermes' `agent.system_prompt` (its user-owned overlay); empty = none
    # first-turn line on the memory, formatted with n = questions finished so far; empty = none
    status_line: tuple[str, str] = ("", "")  # (no question finished yet, some finished)
    mcp_servers: dict = {}

    def __init__(self, model: Optional[str] = None, reasoning: Optional[str] = None, timeout: int = 900):
        self._model = model or os.environ.get("CLB_HERMES_MODEL", "gpt-6-luna")
        self._provider = "anthropic" if self._model.startswith("claude") else "openai-codex"
        if self._provider == "anthropic" and not (os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY")):
            raise ValueError(f"{self._model} needs CLAUDE_CODE_OAUTH_TOKEN or ANTHROPIC_API_KEY")
        if self._model not in PRICES:
            raise ValueError(f"no price for {self._model}; add it to PRICES")
        self._reasoning = reasoning or os.environ.get("CLB_HERMES_REASONING", "high")
        self._timeout = timeout
        self._home: Optional[Path] = None
        self._homes: list[Path] = []
        self._sid: Optional[str] = None
        self._pending_feedback: Optional[str] = None
        self._row: Optional[dict] = None
        self._rows: list[dict] = []
        self._seen_usage: dict[str, int] = {}
        self._hs: Optional[httpx.Client] = None
        self._bank = ""
        self._done = 0  # questions finished in this rollout
        if self.hindsight is not None:
            self._hs_url = os.environ["HINDSIGHT_HTTP_URL"]
            # One API key per arm, so the dev dashboard bills each arm separately (falls back to the shared key).
            self._hs_key = os.environ.get(self.key_env, "") or os.environ.get("HINDSIGHT_HTTP_KEY", "")
            self._hs = httpx.Client(base_url=self._hs_url, timeout=60,
                                    headers={"Authorization": f"Bearer {self._hs_key}"} if self._hs_key else {})
        self._new_bank()

    @property
    def name(self) -> str:
        return type(self).__name__

    # ------------------------------------------------------------------ homes

    def _env(self, home: Path) -> dict[str, str]:
        return {**os.environ, "HERMES_HOME": str(home)}

    def _plugin_dir(self) -> Path:
        return Path(os.path.expanduser(os.environ.get("CLB_HERMES_PLUGIN_DIR", "~/.hermes/plugins/hindsight")))

    def _install_plugin(self, home: Path) -> None:
        # once: homes of a running arm link this copy (delete the template to take a new plugin)
        if (home / "plugins" / "hindsight").exists():
            return
        shutil.copytree(self._plugin_dir(), home / "plugins" / "hindsight",
                        ignore=shutil.ignore_patterns(".venv", "tests", "__pycache__", ".*_cache"))

    @property
    def _template(self) -> Path:
        # Hermes keys its dependency environment on the plugins a home selects, so homes that
        # select the Hindsight plugin share one template and homes that do not share another.
        return TEMPLATE / ("hindsight" if self.hindsight is not None else "plain")

    def _ensure_template(self) -> None:
        """One home whose dependency environment (`installs/`, ~400 MB, built on first launch)
        the arm's homes share by symlink, and which holds the Codex login they copy."""
        t = self._template
        if t in _TEMPLATES_READY:
            return
        (t / "work").mkdir(parents=True, exist_ok=True)
        (t / "config.yaml").write_text("memory:\n  memory_enabled: false\n  user_profile_enabled: false\n"
                                       + ("  provider: hindsight\n" if self.hindsight is not None else ""))
        self._install_plugin(t)
        if self._provider == "openai-codex":
            # the Codex subscription login, imported the way `hermes auth` does (this also builds
            # the template's environment on first use); re-read once per process, so a run starts
            # from the current login
            agent_dir = os.path.expanduser(os.environ.get("HERMES_AGENT_DIR", "~/.hermes/hermes-agent"))
            subprocess.run(
                [_hermes_python(agent_dir), "-I", "-c",
                 f"import sys; sys.path.insert(0, {agent_dir!r}); import hermes_bootstrap\n"
                 "from hermes_cli.auth import _import_codex_cli_tokens as i, _save_codex_tokens as s\n"
                 "t = i(); assert t, 'no Codex login'; s(t)"],
                check=True, capture_output=True, text=True, env=self._env(t), timeout=1800,
            )
        # a gateway start builds the environment for the selected plugins, as an arm's home will
        self._home = t
        self._start_gateway(timeout=1800)
        self._stop_gateway()
        self._home = None
        if not (t / "installs").is_dir():
            raise RuntimeError(f"Hermes built no dependency environment in {t}")
        _TEMPLATES_READY.add(t)

    def _new_home(self) -> Path:
        self._ensure_template()
        home = Path(tempfile.mkdtemp(prefix=f"clb-{self.name}-"))
        (home / "installs").symlink_to(self._template / "installs")
        (home / "cache").mkdir()
        (home / "cache" / "uv").symlink_to(self._template / "cache" / "uv")  # should Hermes sync anyway
        (home / "work").mkdir()
        memory = "true" if self.builtin_memory else "false"
        # Hermes' default deferral list minus session_search, so session_search is as directly
        # visible as `memory` and the plugin's tools; tool_search itself stays at its default.
        # Matches the DolphinBench side (dolphinbench/harness/setups.py, DEFER).
        cfg = (f"model:\n  default: {self._model}\n  provider: {self._provider}\n"
               f"tools:\n  tool_search:\n    defer: {json.dumps(DEFER)}\n"
               + (f"    enabled: {json.dumps(os.environ['CLB_TOOL_SEARCH'])}\n" if os.environ.get("CLB_TOOL_SEARCH") else "")
               + 
               "logging:\n  level: DEBUG\n"  # the plugin logs each auto-recall at DEBUG only
               f"memory:\n  memory_enabled: {memory}\n  user_profile_enabled: {memory}\n")
        # the template's copy, linked: Hermes keys its environment on the plugin's path, and a
        # copy per home would make it rebuild that environment for every home
        (home / "plugins").mkdir()
        (home / "plugins" / "hindsight").symlink_to(self._template / "plugins" / "hindsight")
        if self.hindsight is not None:
            cfg += "  provider: hindsight\n"  # under memory:, so it must come before any other section
            (home / "hindsight").mkdir()
            (home / "hindsight" / "config.json").write_text(json.dumps({
                "mode": "local_external", "api_url": self._hs_url, "api_key": self._hs_key,
                "bank_id": self._bank, **self.hindsight,
            }))
        if self.system_prompt:
            cfg += f"agent:\n  system_prompt: {json.dumps(self.system_prompt)}\n"  # JSON is valid YAML
        if self.mcp_servers:
            cfg += f"mcp_servers: {json.dumps(self.mcp_servers)}\n"
        if self._provider == "anthropic":
            # the token we pass (CLAUDE_CODE_OAUTH_TOKEN), not Claude Code's own login on this Mac, which Hermes
            # otherwise prefers (and refreshes, logging Claude Code out); a revoked one there fails every turn
            cfg += "auth:\n  adopt_external_logins: false\n"
        (home / "config.yaml").write_text(cfg)
        if self._provider == "openai-codex":
            shutil.copy2(self._template / "auth.json", home / "auth.json")
        self._homes.append(home)
        self._home = home
        return home

    def _start_gateway(self, timeout: float = 120) -> None:
        """Start the home's gateway before the clock starts (a cold start is seconds the agent
        does not spend on the question), and wait until it answers."""
        assert self._home is not None
        log = open(self._home / "gateway-amb.log", "ab")
        subprocess.Popen([_hermes_bin(), "gateway", "run", "--quiet", "--idle-exit"], env=self._env(self._home),
                         stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True,
                         cwd=self._home / "work")
        deadline = time.time() + timeout
        while time.time() < deadline:
            r = subprocess.run([_hermes_bin(), "gateway", "status"], env=self._env(self._home),
                               capture_output=True, text=True)
            if "Gateway is running" in r.stdout:
                return
            time.sleep(1)
        raise RuntimeError(f"Hermes gateway did not start in {self._home}")

    def _stop_gateway(self, home: Optional[Path] = None) -> None:
        """Stop the gateway and wait for it to exit: the Hindsight plugin sends any save still
        queued on shutdown, so the bank has the whole question before the next one starts."""
        home = home or self._home
        pid_file = home / "gateway.pid" if home else None
        if not pid_file or not pid_file.exists():
            return
        try:
            pid = int(json.loads(pid_file.read_text())["pid"])
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, ValueError, KeyError, json.JSONDecodeError):
            return
        deadline = time.time() + 60
        while time.time() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.5)
        os.kill(pid, signal.SIGKILL)

    # ------------------------------------------------------------------ one agent turn

    def _turn(self, prompt: str) -> str:
        assert self._home is not None and self._row is not None
        usage_file = self._home / f"usage-{uuid.uuid4().hex[:8]}.json"
        cmd = [_hermes_bin(), "-z", prompt, "-t", ",".join(self.toolsets), "--reasoning", self._reasoning,
               "--usage-file", str(usage_file)]
        if self._sid:
            cmd += ["--resume", self._sid]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=self._env(self._home), capture_output=True, text=True,
                              timeout=self._timeout, cwd=self._home / "work")
        self._row["seconds"] += time.perf_counter() - t0
        self._row["turns"] += 1
        u = json.loads(usage_file.read_text()) if usage_file.exists() else {}
        self._sid = self._sid or u.get("session_id")
        self._record_usage()
        if proc.returncode != 0 or u.get("failed"):
            raise RuntimeError(f"hermes failed (exit {proc.returncode}): {(u.get('failure') or proc.stderr)[-600:]}")
        return proc.stdout.strip()

    def _session_usage(self) -> dict[str, int]:
        """The session's token totals so far, main loop and auxiliary tasks (titles, ...) alike.
        The `--usage-file` mixes per-run and per-session counters on a resumed session, so the
        session store is the one source. Hermes' input_tokens exclude cache reads and writes."""
        keys = ("api_call_count", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens",
                "reasoning_tokens")
        if not self._sid:
            return dict.fromkeys(keys, 0)
        with sqlite3.connect(self._home / "state.db") as db:
            row = db.execute(f"select {', '.join(f'sum({k})' for k in keys)} from session_model_usage "
                             "where session_id=?", (self._sid,)).fetchone()
        return {k: int(v or 0) for k, v in zip(keys, row)}

    def _record_usage(self) -> None:
        now = self._session_usage()
        d = {k: now[k] - self._seen_usage.get(k, 0) for k in now}
        self._seen_usage = now
        p = PRICES[self._model]
        cost = (d["input_tokens"] * p["input"] + d["cache_read_tokens"] * p["cache_read"]
                + d["cache_write_tokens"] * p["cache_write"] + d["output_tokens"] * p["output"]) / 1e6
        prompt = d["input_tokens"] + d["cache_read_tokens"] + d["cache_write_tokens"]
        event = build_usage_event(model=self._model, provider=self._provider, input_tokens=prompt,
                                  output_tokens=d["output_tokens"], reasoning_tokens=d["reasoning_tokens"],
                                  cached_input_tokens=d["cache_read_tokens"],
                                  cache_creation_input_tokens=d["cache_write_tokens"])
        event.cost_usd, event.pricing_source, event.pricing_error = cost, PRICING_SOURCE, None
        self.record_usage_event(event)
        r = self._row
        r["input_tokens"] += prompt
        r["cached_input_tokens"] += d["cache_read_tokens"]
        r["output_tokens"] += d["output_tokens"]
        r["api_calls"] += d["api_call_count"]
        r["cost_usd"] += cost

    # ------------------------------------------------------------------ CL-Bench interface

    def respond(self, query: Query) -> Response:
        if self._sid is None:  # a new question: a new session
            if self._home is None or self.fresh_home_each_question:
                self._new_home()
            self._start_gateway()
            self._seen_usage = {}
            log = self._home / "logs" / "agent.log"
            self._row = {"instance_id": query.instance_id, "instance_index": query.instance_index,
                         "seconds": 0.0, "turns": 0, "api_calls": 0, "input_tokens": 0,
                         "cached_input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0,
                         # the turn that hands the result to memory (feedback_turn arms): included
                         # in the totals above, and reported here so it can be taken out
                         "feedback_seconds": 0.0, "feedback_cost_usd": 0.0, "feedback_input_tokens": 0,
                         "_log_offset": log.stat().st_size if log.exists() else 0}
        # the same prompt as the Claude Code arms (`ClaudeCodeSystem._build_prompt`, no memory line)
        parts = []
        if self._row["turns"] == 0 and self.status_line[0]:
            parts.append(self.status_line[1 if self._done else 0].format(n=self._done) + "\n")
        if self._pending_feedback:
            parts.append(f"FEEDBACK FROM PREVIOUS ACTION: {self._pending_feedback}\n")
        parts += [query.prompt, schema_to_prompt_instruction(query.response_schema), "\n\n"]
        prompt = "\n".join(parts)
        text = self._turn(prompt)
        try:
            action = _parse_action_text(text, query.response_schema)
        except Exception as exc:  # one repair turn, as the Claude arms do
            text = self._turn("\n".join([
                "Your previous response did not match the required benchmark schema.",
                f"Validation error: {exc}", "Previous response:", text,
                "Return ONLY a corrected JSON object for the same task.", "Original prompt:", prompt]))
            action = _parse_action_text(text, query.response_schema)
        self._pending_feedback = None
        return Response(action=action, metadata={"system_type": "hermes", "model": self._model,
                                                 "session_id": self._sid})

    def observe(self, observation: Observation, next_query: Optional[Query] = None) -> None:
        if observation_marks_instance_complete(observation) and self._sid:
            if self.feedback_turn:
                r = self._row
                before = (r["seconds"], r["cost_usd"], r["input_tokens"])
                self._turn(STOCK_TURN.format(feedback=observation.content.strip()))
                r["feedback_seconds"] += r["seconds"] - before[0]
                r["feedback_cost_usd"] += r["cost_usd"] - before[1]
                r["feedback_input_tokens"] += r["input_tokens"] - before[2]
            self._finish_question()
        content = observation.content.strip()
        if content:
            self._pending_feedback = content

    def _finish_question(self) -> None:
        assert self._row is not None and self._home is not None
        self._stop_gateway()
        row = self._row
        row["cost_usd"] = round(row["cost_usd"], 6)
        row["seconds"] = round(row["seconds"], 2)
        row["memory_calls"] = self._memory_calls()
        if self.builtin_memory:
            mem = self._home / "memories"
            row["memory_files"] = {p.name: p.read_text() for p in sorted(mem.glob("*.md"))} if mem.exists() else {}
        offset = row.pop("_log_offset")
        if self.hindsight is not None:
            row["auto_recall"] = self._auto_recalls(offset)
            t0 = time.time()
            row["bank"] = self._wait_bank()
            row["bank_wait_s"] = round(time.time() - t0, 1)
        self._rows.append(row)
        self._done += 1
        self._sid, self._row = None, None
        if self.fresh_home_each_question:
            if not _KEEP_HOMES:
                shutil.rmtree(self._home, ignore_errors=True)
            self._home = None

    def _memory_calls(self) -> dict:
        """The session's memory tool calls by name, and what the first few returned."""
        with sqlite3.connect(self._home / "state.db") as db:
            rows = db.execute("select role, content, tool_calls, tool_name from messages where session_id=? "
                              "order by id", (self._sid,)).fetchall()
        counts: dict[str, int] = {}
        samples: list[dict] = []
        args: list[dict] = []
        for role, content, tool_calls, tool_name in rows:
            if role == "assistant":
                for tc in json.loads(tool_calls or "[]"):
                    fn = (tc.get("function") or {}).get("name", "")
                    counts[fn] = counts.get(fn, 0) + 1
                    if _is_memory_tool(fn) and len(args) < 10:
                        args.append({"tool": fn, "args": str((tc.get("function") or {}).get("arguments", ""))[:400]})
            elif role == "tool" and _is_memory_tool(tool_name or "") and len(samples) < 6:
                samples.append({"tool": tool_name, "out": str(content or "")[:800]})
        memory = {k: v for k, v in counts.items() if _is_memory_tool(k)}
        return {"total": sum(memory.values()), "by_tool": memory, "all_tools": counts, "calls": args,
                "samples": samples}

    # ------------------------------------------------------------------ Hindsight bank

    def _auto_recalls(self, offset: int) -> dict:
        """The plugin's automatic recalls this question, from its DEBUG lines in agent.log
        (`Recall: returned N results`; a log rotated mid-question undercounts)."""
        log = self._home / "logs" / "agent.log"
        if not log.exists():
            return {"calls": 0, "results": []}
        with open(log, "rb") as f:
            f.seek(offset if offset <= log.stat().st_size else 0)
            text = f.read().decode(errors="replace")
        results = [int(m) for m in re.findall(r"Recall: returned (\d+) results", text)]
        return {"calls": len(results), "results": results}

    def _new_bank(self) -> None:
        if self.hindsight is not None:
            self._bank = f"memstudy-clb-{self.name.lower()}-{uuid.uuid4().hex[:8]}"

    def _ops_total(self, status: str = "") -> int:
        # the operations list, not /stats: the server's stats can lag minutes behind
        r = self._hs.get(f"/v1/default/banks/{self._bank}/operations",
                         params={"limit": 1, **({"status": status} if status else {})})
        return 0 if r.status_code == 404 else int(r.raise_for_status().json().get("total", 0))

    def _wait_bank(self, arrive_s: float = 120, timeout: float = 900) -> dict:
        """Wait until this question's save has reached the bank and every operation on it
        (retain, consolidation) is done, as `amb_claude_stock_hindsight` does."""
        before = self._rows[-1]["bank"]["operations"] if self._rows and "bank" in self._rows[-1] else 0
        start = time.time()
        while time.time() < start + timeout:
            total = self._ops_total()
            if total > before and not (self._ops_total("pending") or self._ops_total("processing")):
                return {"operations": total, "failed": self._ops_total("failed")}
            if total <= before and time.time() > start + arrive_s:
                raise RuntimeError(f"bank {self._bank}: nothing saved for this question after {arrive_s}s")
            time.sleep(2)
        raise RuntimeError(f"bank {self._bank}: still busy after {timeout}s")

    # ------------------------------------------------------------------ lifecycle

    def reset(self) -> None:
        self._stop_gateway()
        for home in self._homes:
            shutil.rmtree(home, ignore_errors=True)
        self._homes, self._home, self._sid, self._row = [], None, None, None
        self._rows, self._pending_feedback, self._done = [], None, 0
        if self._hs is not None and self._bank:
            self._hs.delete(f"/v1/default/banks/{self._bank}")
        self._new_bank()

    def get_run_artifacts(self) -> dict[str, Any]:
        mem = self._home / "memories" if self._home else None
        return {
            "artifact_type": "hermes",
            "model": self._model, "provider": self._provider, "reasoning": self._reasoning,
            "toolsets": list(self.toolsets), "pricing_source": PRICING_SOURCE,
            "hindsight_bank": self._bank or None,
            "memory_files": {p.name: p.read_text() for p in sorted(mem.glob("*.md"))} if mem and mem.exists() else {},
            "per_question": list(self._rows),
        }

    def __del__(self) -> None:
        for home in getattr(self, "_homes", []):
            self._stop_gateway(home)
            if not _KEEP_HOMES:
                shutil.rmtree(home, ignore_errors=True)


@register_system("amb_hermes_none")
class HermesNone(_HermesArm):
    fresh_home_each_question = True
    feedback_turn = False  # as amb_stateless: a reply nothing would keep


# Hatchery's raw-log prompt (clavia-labs/agent-memory-benchmarks, sessions.ts), as on DolphinBench,
# with "the user's apps" -> "the database" and "app tools" -> "QUERY/ANSWER actions" for this task.
RAWLOG_PROMPT = (
    "You have access to the database and past session logs. Each past session is stored verbatim and searchable.\n"
    "Before acting on the user's request, search the user's past sessions using session_search to check relevant "
    "preferences, contacts, dates, policies, and any updates.\n"
    "Always check whether later sessions updated earlier facts or rules, then complete the request accurately "
    "using the available QUERY/ANSWER actions."
)


@register_system("amb_hermes_rawlog")
class HermesRawlog(_HermesArm):
    toolsets = ("memory", "session_search")
    system_prompt = RAWLOG_PROMPT


@register_system("amb_hermes_default")
class HermesDefault(_HermesArm):
    """Hermes as shipped: built-in memory (MEMORY.md + USER.md) and session_search, no instruction."""
    toolsets = ("memory", "session_search")
    builtin_memory = True


# Hatchery's CL-Bench raw log (clavia-labs/agent-memory-benchmarks@69d7a69, benchmarks/cl-bench/sessions_sidecar.ts,
# mode "log": the published "Raw logs" row, Haiku 5.5 .293). LOG_INSTRUCTIONS verbatim, the tool names mapped to
# Hermes' MCP names (as on DolphinBench: with the bare names the agent hunts for a file).
LOG_LOG_PROMPT = (
    "You are an online continual-learning agent.\n"
    "All prior completed episodes (prompts, actions, observations, and final feedback) are stored verbatim in "
    "per-episode SQLite DBs and synced to index.sqlite.\n"
    "When prior episodes exist, use mcp__log__sessions_list, mcp__log__sessions_search, mcp__log__sessions_read, and "
    "mcp__log__sessions_query (SQLite SQL) directly to inspect schemas, learned rules, past errors, and successful "
    "patterns before acting.\n"
    "Always end your response with a single valid JSON object matching the required JSON schema.\n"
    "The benchmark executes the JSON action you return (for example QUERY or ANSWER); use QUERY to explore the task "
    "environment rather than guessing early or claiming you lack a tool."
)
# its first-turn line (sessions_sidecar.ts /respond, isFirstTurn)
LOG_STATUS = ("[Memory status: 0 prior episodes yet (this is the first episode).]",
              "[Memory status: {n} completed prior episodes (seq 1..{n}) are stored in sessions/ and indexed in "
              "index.sqlite. Use mcp__log__sessions_* tools if prior experience helps.]")
# the same line for Hindsight (CLB_MEMORY_STATUS), only the store and tool swapped
HS_STATUS = (LOG_STATUS[0], "[Memory status: {n} completed prior episodes (seq 1..{n}) are stored in Hindsight. "
                            "Use hindsight_recall if prior experience helps.]")


# Both arms recall against the current message (recall_sync, as the DolphinBench driver sets it),
# so the only difference between them is memory_mode. recall_types keeps the plugin's default.
@register_system("amb_hermes_inject")
class HermesInject(_HermesArm):
    hindsight = {"memory_mode": "context", "recall_sync": True}
    key_env = "HS_KEY_CLBENCH_INJECT"


@register_system("amb_hermes_hybrid")
class HermesHybrid(_HermesArm):
    # experiment overrides: CLB_HS_EXTRA (plugin config JSON on top), CLB_HS_PROMPT (agent.system_prompt)
    hindsight = {"recall_sync": True, **json.loads(os.environ.get("CLB_HS_EXTRA") or "{}")}
    system_prompt = os.environ.get("CLB_HS_PROMPT", "")
    key_env = "HS_KEY_CLBENCH_HYBRID"
    status_line = HS_STATUS if os.environ.get("CLB_MEMORY_STATUS") else ("", "")


def _log_mcp() -> tuple[str, list[str]]:
    """The log server script, and the command that runs Python for it: by default uv with mcp 1.x (the server
    uses mcp's low-level decorator API, which mcp 2 dropped; Hermes' own environment has mcp 2)."""
    script = os.path.expanduser(os.environ.get("CLB_LOG_MCP", "~/dev/amb-hermes/dolphinbench/harness/log_mcp.py"))
    if python := os.environ.get("CLB_LOG_PYTHON"):
        return script, [python]
    return script, [shutil.which("uv") or "uv", "run", "--no-project", "--quiet", "--with", "mcp==1.30.0", "python"]


@register_system("amb_hermes_rawlog_log")
class HermesRawlogLog(_HermesArm):
    toolsets = ("log",)  # the log MCP server only: no memory, files, terminal or code
    system_prompt = LOG_LOG_PROMPT
    status_line = LOG_STATUS
    fresh_home_each_question = True  # nothing carries over but the log
    feedback_turn = False  # the result goes into the log instead, as `FEEDBACK: ...`

    def __init__(self, model: Optional[str] = None, reasoning: Optional[str] = None, timeout: int = 900):
        super().__init__(model, reasoning, timeout)
        import importlib.util
        script, python = _log_mcp()
        spec = importlib.util.spec_from_file_location("log_mcp", script)
        self._log = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self._log)  # stdlib only at import; `mcp` is needed by the server alone
        self._logdir = Path(tempfile.mkdtemp(prefix="clb-rawlog-log-"))
        self._db = self._logdir / "index.sqlite"
        self._log.add_episode(str(self._db), 0, [])
        self._episode: list[dict] = []
        self.mcp_servers = {"log": {"command": python[0],
                                    "args": [*python[1:], script, "serve", "--kind", "sessions", "--db", str(self._db)],
                                    "tools": {"resources": False, "prompts": False}}}

    def respond(self, query: Query) -> Response:
        # what Hatchery logs: the task prompt (no schema footer), then the action it returned
        self._episode.append({"role": "user", "content": query.prompt or "(no content)"})
        resp = super().respond(query)
        self._episode.append({"role": "assistant", "content": resp.action.model_dump_json()})
        return resp

    def observe(self, observation: Observation, next_query: Optional[Query] = None) -> None:
        if content := observation.content.strip():
            self._episode.append({"role": "user", "content": f"FEEDBACK: {content}"})
        if observation_marks_instance_complete(observation) and self._episode:
            self._log.add_episode(str(self._db), self._done + 1, self._episode)  # before _done moves on
            self._episode = []
        super().observe(observation, next_query)

    def reset(self) -> None:
        super().reset()
        self._db.unlink(missing_ok=True)
        self._log.add_episode(str(self._db), 0, [])
        self._episode = []

    def get_run_artifacts(self) -> dict[str, Any]:
        out = super().get_run_artifacts()
        with sqlite3.connect(self._db) as db:
            out["log_turns"] = db.execute("select count(*) from turns").fetchone()[0]
        return out


# The same raw log stored in and searched on Hindsight sessions (dolphinbench/harness/hs_sessions_mcp.py --kind
# sessions): each finished episode appended to its own session in a fresh bank (chunks retain, no observations: no
# LLM on the server), read with Hindsight's session search, turns and session list. sessions_query (SQL) has no
# Hindsight counterpart and is dropped; the prompt and status line name only the tools there are.
HS_LOG_PROMPT = LOG_LOG_PROMPT.replace(
    "per-episode SQLite DBs and synced to index.sqlite", "Hindsight, one session per episode").replace(
    "mcp__log__sessions_list, mcp__log__sessions_search, mcp__log__sessions_read, and "
    "mcp__log__sessions_query (SQLite SQL) directly", "mcp__log__sessions_list, mcp__log__sessions_search, and "
    "mcp__log__sessions_read directly")
HS_LOG_STATUS = (LOG_STATUS[0], LOG_STATUS[1].replace("are stored in sessions/ and indexed in index.sqlite",
                                                      "are stored in Hindsight"))
assert HS_LOG_PROMPT.count("Hindsight") == 1 and "sessions_query" not in HS_LOG_PROMPT and HS_LOG_STATUS[1] != LOG_STATUS[1]


@register_system("amb_hermes_rawlog_hs")
class HermesRawlogHs(HermesRawlogLog):
    system_prompt = HS_LOG_PROMPT
    status_line = HS_LOG_STATUS

    def __init__(self, model: Optional[str] = None, reasoning: Optional[str] = None, timeout: int = 900):
        _HermesArm.__init__(self, model, reasoning, timeout)
        import importlib.util
        script = str(Path(__file__).resolve().parents[3] / "dolphinbench" / "harness" / "hs_sessions_mcp.py")
        spec = importlib.util.spec_from_file_location("hs_sessions_mcp", script)
        self._hsl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self._hsl)
        _, python = _log_mcp()
        self._script, self._python = script, python
        self._episode: list[dict] = []
        self._open_bank()

    def _open_bank(self) -> None:
        self._bank = f"amb-hslog-clb-{uuid.uuid4().hex[:8]}"
        self._store = self._hsl.HS(os.environ["HINDSIGHT_HTTP_URL"], os.environ.get("HINDSIGHT_HTTP_KEY", ""), self._bank)
        self._store.setup_bank()
        self.mcp_servers = {"log": {"command": self._python[0],
                                    "args": [*self._python[1:], self._script, "serve", "--kind", "sessions"],
                                    "env": {"HS_URL": self._store.url, "HS_KEY": self._store.key, "HS_BANK": self._bank},
                                    "tools": {"resources": False, "prompts": False}}}

    def observe(self, observation: Observation, next_query: Optional[Query] = None) -> None:
        if content := observation.content.strip():
            self._episode.append({"role": "user", "content": f"FEEDBACK: {content}"})
        if observation_marks_instance_complete(observation) and self._episode:
            self._hsl.add_episode(self._store, self._done + 1, self._episode)  # before _done moves on
            self._episode = []
        _HermesArm.observe(self, observation, next_query)

    def reset(self) -> None:
        _HermesArm.reset(self)  # the old bank stays on the server, for inspection
        self._episode = []
        self._open_bank()

    def get_run_artifacts(self) -> dict[str, Any]:
        out = _HermesArm.get_run_artifacts(self)
        out["hindsight_bank"] = self._bank
        out["log_turns"] = sum(s["turn_count"] for s in self._store.sessions()["items"])
        return out
