"""The one way AMB runs the Hermes agent, for every benchmark: one run = one fresh container.

A benchmark says what the run needs (prompt, toolsets, MCP servers, files to copy in, environment);
this module adds the memory set-up, runs `hermes -z` inside a container built from `agents/hermes`,
and returns the reply, token usage and every tool call with its arguments. The container sees only
what was copied in for that run: never the benchmark's tests or answers, other runs, or the host.

Memory set-ups (the same five for every benchmark):
  none              no memory: built-in memory, session search and Hindsight all off
  default           Hermes as shipped: built-in memory (MEMORY.md / USER.md) and session_search
  rawlog            session_search over a session store of the history, plus the raw-log
                    instruction from Hatchery's raw-log agent (see RAWLOG_INSTRUCTION)
  hindsight-context Hindsight plugin 2.0.0, recall on the current message injected, no tools
  hindsight-hybrid  Hindsight plugin 2.0.0 as shipped: injected recall plus its tools

Containers: `docker` (local) or `kubernetes` (AMB_HERMES_K8S_CONTEXT / _NAMESPACE): the same calls,
one fresh container per run. Image: AMB_HERMES_IMAGE (default `amb-hermes`).
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

SETUPS = ("none", "default", "rawlog", "rawlog-log", "rawlog-hs", "hindsight-context", "hindsight-hybrid")

PERSONALITY = "You are Hermes Agent. Be direct, helpful, concise, and use tools to complete requested actions."
# The instruction Hatchery's raw-log agent ran with (clavia-labs/agent-memory-benchmarks@69d7a69,
# benchmarks/dolphinbench/sessions.ts SYSTEM_PROMPT), its tool names mapped to Hermes' session_search.
# The Hindsight plugin ships its own guidance to search memory when needed; this gives the raw log the same.
RAWLOG_INSTRUCTION = (
    "You have access to the user's apps and past session logs. Each past session is stored verbatim and searchable.\n"
    "Before acting on the user's request, search the user's past sessions using session_search to check relevant "
    "preferences, contacts, dates, policies, and any updates.\n"
    "Always check whether later sessions updated earlier facts or rules, then complete the request accurately using "
    "the available app tools."
)
# Hatchery's published raw log (clavia-labs/agent-memory-benchmarks benchmarks/dolphinbench/log.ts SYSTEM_PROMPT,
# the 85.7% "Raw logs (Tardigrade)" row): the log tools are served by dolphinbench/harness/log_mcp.py.
LOG_INSTRUCTION = (
    "You are a helpful personal assistant with access to the user's apps and verbatim thread event log.\n"
    "All past messages from the user are stored as `MessageLog` events (`{ seq, date, content }`) in your thread event log.\n"
    "Before acting on the user's request, use the log tools (`mcp__log__log_search`, `mcp__log__log_query`, `mcp__log__log_describe`) to search and "
    "read relevant past messages, preferences, contacts, dates, policies, and updates.\n"
    "Always check whether later messages updated earlier facts or rules, then complete the request accurately using "
    "the available app tools."
)
# rawlog-hs: the same instruction, the log served from Hindsight sessions (dolphinbench/harness/hs_sessions_mcp.py):
# its search and a read for whole messages; log.ts' SQL tools (log_query, log_describe) have no Hindsight counterpart.
HS_LOG_INSTRUCTION = LOG_INSTRUCTION.replace(
    "(`mcp__log__log_search`, `mcp__log__log_query`, `mcp__log__log_describe`)", "(`mcp__log__log_search`, `mcp__log__log_read`)")
assert HS_LOG_INSTRUCTION != LOG_INSTRUCTION
# Hermes' default deferred-tool list (hermes_cli/config_defaults.py at the pinned commit) minus
# session_search, so the raw log's search is as visible as the memory tool and the plugin's tools.
DEFER = ["computer_use", "image_generate", "todo_list", "process_manage", "cronjob_manage", "browser_vault",
         "text_to_speech", "manage_connections", "drive_preview", "gui_tour", "desktop_preview", "annotate_preview",
         "manage_catalog", "show_tip", "desktop_project", "close_terminal", "set_theme", "read_terminal",
         "read_window_below", "focus_pane"]
MEMORY_TOOLS = ("memory", "session_search")

HOME = "/home/agent/.hermes"   # the image's unprivileged user (agents/hermes/Dockerfile)
PROFILE = "amb"
PROFILE_DIR = f"{HOME}/profiles/{PROFILE}"
WORK = "/home/agent/work"
_SECRET_RE = re.compile(r"(sk-ant-[A-Za-z0-9_-]{20,}|sk-[A-Za-z0-9_-]{20,}|hsk_[A-Za-z0-9_-]{16,}|AIzaSy[A-Za-z0-9_-]{25,})")


def redact(text: str) -> str:
    """Strip secret-shaped strings from anything kept (tool output can echo the environment)."""
    return _SECRET_RE.sub("REDACTED", text or "")


@dataclass
class Memory:
    """A run's memory set-up and what it reads."""
    setup: str
    bank: str = ""                      # hindsight-*: the bank to recall from
    hindsight_url: str = ""
    hindsight_key: str = ""
    read_only: bool = True              # hindsight-*: never write to the bank (auto-retain off, retain tool a no-op)
    store: Path | None = None           # rawlog: the session store (state.db) holding the history
    home: Path | None = None            # default: a profile dir Hermes built by going through the history

    def __post_init__(self) -> None:
        if self.setup not in SETUPS:
            raise ValueError(f"unknown Hermes memory set-up {self.setup!r}; one of {SETUPS}")


@dataclass
class Run:
    prompt: str
    model: str                          # e.g. claude-haiku-5-5 (Claude auth) or gpt-5.6-luna (Codex login)
    memory: Memory
    toolsets: list[str] = field(default_factory=lambda: ["hermes-cli"])
    mcp_servers: dict = field(default_factory=dict)
    files: dict[str, Path] = field(default_factory=dict)   # container path -> local file or dir
    env: dict[str, str] = field(default_factory=dict)      # environment of the hermes process
    reasoning: str = "high"
    max_turns: int = 60
    timeout: int = 900


@dataclass
class Result:
    exit: int
    reply: str
    stderr: str
    seconds: float
    usage: dict | None
    tool_calls: list[dict]              # every call: {"name", "args"} (deferred calls unwrapped, redacted)
    collected: dict[str, Path]          # container path -> local copy, for the files asked back
    transcript: str = ""

    @property
    def memory_calls(self) -> int:
        return sum(c["name"] in MEMORY_TOOLS or c["name"].startswith("hindsight_") or "log_" in c["name"] for c in self.tool_calls)


def provider_for(model: str) -> dict:
    if model.startswith("claude"):
        return {"provider": "anthropic", "default": model}
    return {"provider": "openai-codex", "default": model, "api_mode": "codex_responses"}


def profile_config(run: Run) -> dict:
    """config.yaml for the run's profile: the one place a memory set-up turns into Hermes settings."""
    s = run.memory.setup
    builtin = s == "default"
    keep = {"memory": s in ("default", "hindsight-context", "hindsight-hybrid"), "session_search": s in ("default", "rawlog")}
    config = {
        "_config_version": 54,
        "model": {**provider_for(run.model), "context_length": 1050000},
        "memory": {"memory_enabled": builtin, "user_profile_enabled": builtin,
                   **({"provider": "hindsight"} if s.startswith("hindsight") else {})},
        "toolsets": run.toolsets,
        "platform_toolsets": {"cli": run.toolsets},
        "tools": {"tool_search": {"defer": DEFER, "enabled": os.environ.get("AMB_TOOL_SEARCH", "auto")}},
        "agent": {
            "personalities": {"default": PERSONALITY},
            **({"system_prompt": RAWLOG_INSTRUCTION} if s == "rawlog" else {}),
            **({"system_prompt": LOG_INSTRUCTION} if s == "rawlog-log" else {}),
            **({"system_prompt": HS_LOG_INSTRUCTION} if s == "rawlog-hs" else {}),
            **({"system_prompt": os.environ["AMB_HS_PROMPT"]} if s.startswith("hindsight") and os.environ.get("AMB_HS_PROMPT") else {}),
            "api_max_retries": 8, "retry_rate_limits_until_success": True,
            "reasoning_effort": run.reasoning, "max_turns": run.max_turns,
            "disabled_toolsets": [t for t, on in keep.items() if not on],
        },
    }
    if os.environ.get("AMB_PROMPT_SUFFIX"):   # experiments: same extra lines for every set-up
        prompt = config["agent"].get("system_prompt", "")
        config["agent"]["system_prompt"] = (prompt + "\n" if prompt else "") + os.environ["AMB_PROMPT_SUFFIX"]
    if run.mcp_servers:
        config["mcp_servers"] = run.mcp_servers
    if s.startswith("hindsight"):
        config["hindsight"] = hindsight_config(run.memory)
    return config


def hindsight_config(m: Memory) -> dict:
    # recall_sync: recall against the current message (the plugin otherwise recalls in the background for
    # the NEXT turn, so a one-message task would get nothing). The key sits in the config, which the plugin
    # reads before any environment variable, so each set-up can bill to its own key.
    return {"mode": "local_external", "api_url": m.hindsight_url, "api_key": m.hindsight_key, "bank_id": m.bank,
            "budget": "mid", "memory_mode": "context" if m.setup == "hindsight-context" else "hybrid",
            "auto_recall": True, "recall_sync": True, "auto_retain": not m.read_only,
            **json.loads(os.environ.get("AMB_HS_EXTRA") or "{}")}   # experiments: extra plugin settings


def secrets_env(model: str) -> str:
    """The profile's .env: model auth from the caller's environment (never from the host's agent logins)."""
    if model.startswith("claude"):
        tok = os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY")
        if not tok:
            raise RuntimeError("a Claude model needs CLAUDE_CODE_OAUTH_TOKEN or ANTHROPIC_API_KEY")
        name = "CLAUDE_CODE_OAUTH_TOKEN" if os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") else "ANTHROPIC_API_KEY"
        return f"{name}={tok}\n"
    return ""


def codex_auth(model: str) -> str | None:
    """A Codex-login model: Hermes' auth store holding only the openai-codex credential (AMB_HERMES_CODEX_AUTH)."""
    if model.startswith("claude"):
        return None
    path = Path(os.environ.get("AMB_HERMES_CODEX_AUTH", Path.home() / ".hermes" / "auth.json")).expanduser()
    auth = json.loads(path.read_text())
    pool = {"openai-codex": auth["credential_pool"]["openai-codex"]}
    return json.dumps({**auth, "credential_pool": pool, "active_provider": "openai-codex"})


# ---- containers -------------------------------------------------------------------------------------

class Container:
    """One fresh container: start, copy in, run, copy out, remove."""

    def put(self, local: Path, remote: str) -> None: ...
    def get(self, remote: str, local: Path) -> bool: ...
    def sh(self, script: str, stdin: str | None = None, timeout: int = 120) -> subprocess.CompletedProcess: ...
    def stop(self) -> None: ...


class Docker(Container):
    def __init__(self, image: str) -> None:
        p = subprocess.run(["docker", "run", "-d", "--rm", image, "sleep", "infinity"], capture_output=True, text=True)
        if p.returncode:
            raise RuntimeError(f"docker run failed: {p.stderr.strip()[:300]}")
        self.id = p.stdout.strip()

    def put(self, local: Path, remote: str) -> None:
        self.sh(f"mkdir -p {shlex.quote(str(Path(remote).parent))}")
        subprocess.run(["docker", "cp", str(local), f"{self.id}:{remote}"], check=True, capture_output=True)
        # docker cp keeps the host's owner and modes (a 0700 temp dir): hand the copy to the agent user
        subprocess.run(["docker", "exec", "-u", "0", self.id, "chown", "-R", "agent", remote], check=True, capture_output=True)

    def get(self, remote: str, local: Path) -> bool:
        return subprocess.run(["docker", "cp", f"{self.id}:{remote}", str(local)], capture_output=True).returncode == 0

    def sh(self, script, stdin=None, timeout=120):
        return subprocess.run(["docker", "exec", "-i", self.id, "sh", "-c", script], input=stdin,
                              capture_output=True, text=True, errors="replace", timeout=timeout)

    def stop(self) -> None:
        subprocess.run(["docker", "rm", "-f", self.id], capture_output=True)


class Kubernetes(Container):
    """A pod per run in AMB_HERMES_K8S_NAMESPACE; nothing mounted, no service account token."""

    def __init__(self, image: str) -> None:
        self.k = ["kubectl", *(["--context", c] if (c := os.environ.get("AMB_HERMES_K8S_CONTEXT")) else []),
                  "-n", os.environ.get("AMB_HERMES_K8S_NAMESPACE", "amb")]
        self.id = f"hermes-{uuid.uuid4().hex[:10]}"
        spec = {"spec": {
            "automountServiceAccountToken": False, "restartPolicy": "Never",
            **({"nodeSelector": json.loads(ns)} if (ns := os.environ.get("AMB_HERMES_K8S_NODE_SELECTOR")) else {}),
            "tolerations": [{"key": "cloud.google.com/gke-spot", "operator": "Exists", "effect": "NoSchedule"}],
            "containers": [{"name": "agent", "image": image, "command": ["sleep", "infinity"],
                            "resources": {"requests": {"cpu": os.environ.get("AMB_HERMES_K8S_CPU", "500m"), "memory": "1536Mi"},
                                          "limits": {"cpu": "2", "memory": "4Gi"}}}]}}
        p = subprocess.run([*self.k, "run", self.id, f"--image={image}", "--restart=Never", "--labels=app=amb-hermes",
                            f"--overrides={json.dumps(spec)}"], capture_output=True, text=True)
        if p.returncode:
            raise RuntimeError(f"kubectl run failed: {p.stderr.strip()[:300]}")
        w = subprocess.run([*self.k, "wait", "--for=condition=Ready", f"pod/{self.id}", "--timeout=300s"],
                           capture_output=True, text=True)
        if w.returncode:
            self.stop()
            raise RuntimeError(f"pod {self.id} not ready: {w.stderr.strip()[:300]}")

    def put(self, local: Path, remote: str) -> None:
        self.sh(f"mkdir -p {shlex.quote(str(Path(remote).parent))}")
        subprocess.run([*self.k, "cp", str(local), f"{self.id}:{remote}"], check=True, capture_output=True)

    def get(self, remote: str, local: Path) -> bool:
        return subprocess.run([*self.k, "cp", f"{self.id}:{remote}", str(local)], capture_output=True).returncode == 0

    def sh(self, script, stdin=None, timeout=120):
        return subprocess.run([*self.k, "exec", "-i", self.id, "--", "sh", "-c", script], input=stdin,
                              capture_output=True, text=True, errors="replace", timeout=timeout)

    def stop(self) -> None:
        subprocess.run([*self.k, "delete", "pod", self.id, "--wait=false"], capture_output=True)


def container() -> Container:
    image = os.environ.get("AMB_HERMES_IMAGE", "amb-hermes")
    return Kubernetes(image) if os.environ.get("AMB_HERMES_BACKEND") == "kubernetes" else Docker(image)


# ---- one run ----------------------------------------------------------------------------------------

_TOOL_CALLS_SQL = ("select tool_calls from messages where session_id = '{sid}' and role = 'assistant' "
                   "and tool_calls is not null order by rowid")


def run(spec: Run, collect: list[str] = ()) -> Result:
    """Run one Hermes turn in a fresh container; `collect`: container files to copy back afterwards."""
    c = container()
    try:
        return _run_in(c, spec, collect)
    finally:
        c.stop()


def _run_in(c: Container, spec: Run, collect: list[str]) -> Result:
    m = spec.memory
    c.sh(f"mkdir -p {PROFILE_DIR} {WORK}")
    if m.setup == "default" and m.home:
        c.put(m.home / "memories", f"{PROFILE_DIR}/memories")
        c.put(m.home / "state.db", f"{PROFILE_DIR}/state.db")
    if m.setup == "rawlog" and m.store:
        c.put(m.store, f"{PROFILE_DIR}/state.db")
    for remote, local in spec.files.items():
        c.put(local, remote)
    import yaml  # noqa: PLC0415 (only runs need it)
    c.sh(f"cat > {PROFILE_DIR}/config.yaml", stdin=yaml.safe_dump(profile_config(spec), sort_keys=False))
    c.sh(f"umask 077; cat > {PROFILE_DIR}/.env", stdin=secrets_env(spec.model)
         + (f"HINDSIGHT_API_KEY={m.hindsight_key}\n" if m.setup.startswith("hindsight") else ""))
    if auth := codex_auth(spec.model):
        c.sh(f"umask 077; cat > {PROFILE_DIR}/auth.json", stdin=auth)
    if m.setup.startswith("hindsight"):
        c.sh(f"mkdir -p {PROFILE_DIR}/plugins {PROFILE_DIR}/hindsight && cp -r /opt/hindsight-plugin {PROFILE_DIR}/plugins/hindsight "
             f"&& cat > {PROFILE_DIR}/hindsight/config.json", stdin=json.dumps(hindsight_config(m), indent=2))
        if plugin := os.environ.get("AMB_HS_PLUGIN_DIR"):   # experiments: a modified plugin
            for f in Path(plugin).glob("*.py"):
                c.put(f, f"{PROFILE_DIR}/plugins/hindsight/{f.name}")
    # some Docker hosts (OrbStack) run `docker exec` with umask 000; Hermes refuses a group/world-writable profile
    c.sh(f"chmod -R go-w {HOME} {WORK}")
    env = {"HERMES_HOME": HOME, **({"DOLPHINBENCH_HINDSIGHT_READ_ONLY": "1"} if m.read_only else {}), **spec.env}
    exports = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
    t0 = time.perf_counter()
    try:
        p = c.sh(f"cd {WORK} && {exports} hermes -p {PROFILE} -z \"$(cat)\" --usage-file /tmp/usage.json",
                 stdin=spec.prompt, timeout=spec.timeout)
        code, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        code, out, err = 124, "", f"timed out after {spec.timeout}s"
    seconds = time.perf_counter() - t0
    usage_raw = c.sh("cat /tmp/usage.json 2>/dev/null").stdout
    usage = json.loads(usage_raw) if usage_raw.strip() else None
    sid = (usage or {}).get("session_id", "")
    rows = c.sh(f"sqlite3 -json {PROFILE_DIR}/state.db \"{_TOOL_CALLS_SQL.format(sid=sid.replace(chr(39), ''))}\"").stdout
    transcript = ""
    if os.environ.get("AMB_HERMES_TRANSCRIPT"):   # experiments: the whole session, injected recall included
        q = sid.replace(chr(39), "")
        transcript = redact(c.sh(f"(sqlite3 -json {PROFILE_DIR}/state.db \"select * from messages where session_id='{q}' order by rowid\"; "
                                 f"echo; echo ===LOGS; tail -c 60000 {PROFILE_DIR}/logs/*.log {HOME}/logs/*.log 2>/dev/null) "
                                 f"| iconv -f utf-8 -t utf-8 -c").stdout)
    collected = {}
    if collect:
        tmp = Path(tempfile.mkdtemp(prefix="amb-hermes-"))
        for remote in collect:
            local = tmp / Path(remote).name
            if c.get(remote, local):
                collected[remote] = local
    return Result(exit=code, reply=redact(out.strip()), stderr=redact(err.strip()[-600:]), seconds=round(seconds, 1),
                  usage=usage, tool_calls=parse_tool_calls(rows), collected=collected, transcript=transcript)


def parse_tool_calls(rows_json: str) -> list[dict]:
    """Every tool call of the session, in order, with arguments; Hermes' deferred `tool_call` wrapper
    is unwrapped to the tools it names (one, or a batch under "calls")."""
    try:
        rows = json.loads(rows_json) if rows_json.strip() else []
    except ValueError:
        return []
    calls = []
    for row in rows:
        for tc in json.loads(row.get("tool_calls") or "[]"):
            fn = tc.get("function") or {}
            name, args = fn.get("name", ""), fn.get("arguments") or "{}"
            try:
                parsed = json.loads(args) if isinstance(args, str) else args
            except ValueError:
                parsed = {"raw": args}
            if name != "tool_call":
                calls.append({"name": name, "args": json.loads(redact(json.dumps(parsed)))})
                continue
            entries = parsed.get("calls") if isinstance(parsed.get("calls"), list) else [parsed]
            for e in entries:
                e = e or {}
                calls.append({"name": e.get("name") or "tool_call",
                              "args": json.loads(redact(json.dumps(e.get("arguments") or e.get("args") or {})))})
    return calls
