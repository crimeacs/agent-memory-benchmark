"""Triage mode: one Hermes agent walks a whole triagebench stream; the memory provider's name picks
what carries over between events.

  hermes-none     nothing carries over: memory and session_search off, so a new session sees only its
                  own ticket; announcements and resolutions are not sent (nothing would keep them)
  hermes-default  Hermes as shipped: one home for the stream, built-in memory (MEMORY.md / USER.md)
                  and session_search on, no instruction added
  hermes-rawlog   one home for the stream, session_search over every past session, plus Hatchery's
                  "search before acting" instruction (as in the memory study)
  hermes-rawlog-hs hermes-rawlog with Hindsight as the store: Hermes' session_search off, and in its place
                  a session_search over Hindsight sessions (dolphinbench/harness/hs_sessions_mcp.py --kind hermes).
                  After each event its conversation (prompt and reply; for a ticket, the resolution and its
                  reply too) is appended to a Hindsight session, in a fresh bank set to chunks retain with no
                  observations (no LLM on the server). The same instruction, naming that tool; nothing injected.
  hermes-hindsight one home for the stream with the official Hindsight plugin (the catalog copy in
                  ~/.hermes/plugins/hindsight), as the memory study's hybrid arm sets it: auto-retain,
                  recall on the current message, its tools. One new bank per stream, kept afterwards.
                  After each event the run waits until the bank has saved it (not timed per ticket).

Every set-up keeps one Hermes home for the whole stream (a new home costs ~75 s of start-up). Hermes
runs every turn in the home's gateway, so before each event the gateway is restarted (~1.5 s, not
timed) with its clock moved to the event's date and time (time-machine, via a sitecustomize on
PYTHONPATH; TLS keeps the real clock): Hermes, its session store and the Hindsight plugin all date a
ticket when it arrived, as a desk working in real time would. Each event is a new `hermes -z` session. A ticket's answer is graded at once; then its resolution
(the right answer and why) is sent in the same session, so the set-ups that keep sessions keep the
ticket, the answer and the fix together. The handbook is the system prompt (`agent.system_prompt`),
never the ticket, so a set-up that saves sessions does not save it again each time.

Hermes runs headless in a throwaway HERMES_HOME (never ~/.hermes) with only the `memory` toolset
(plus `session_search` where the set-up has it): no shell, files or web. Model: Claude Haiku 5.5 on
the Claude subscription (CLAUDE_CODE_OAUTH_TOKEN, written to the home's .env, as the memory study's
setups.py does).

Env: HERMES_BIN (the pinned Hermes, e.g. ~/.cache/amb/dolphinbench-hermes/.venv/bin/hermes),
TRIAGE_MODEL (claude-haiku-5-5), TRIAGE_REASONING (high), TRIAGE_TICKETS (stop after N tickets), TRIAGE_BANK_WAIT (idle | background),
TRIAGE_BANK + TRIAGE_SKIP_TICKETS (resume a stream in an existing bank), TRIAGE_KEEP_HOMES (keep the whole homes; they hold the token in .env), TRIAGE_TRACE_DIR (where each
stream's trace is kept, default outputs/triage/traces: Hermes' state.db, logs and notes, no secrets).
hermes-hindsight: HINDSIGHT_HTTP_URL (the server), HS_KEY_TRIAGE (a key used only by this benchmark,
so the dashboard bills its server cost apart; falls back to HINDSIGHT_HTTP_KEY), TRIAGE_PLUGIN_DIR (default
~/.hermes/plugins/hindsight).
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import tempfile
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

from ..dataset import triagebench as tb
from ..memory.base import MemoryProvider
from ..models import AnswerResult
from .base import ResponseMode

# set-up -> (built-in memory, toolsets, raw-log instruction, keeps anything between events)
ARMS = {
    "hermes-none": (False, ("memory",), False, False),
    "hermes-default": (True, ("memory", "session_search"), False, True),
    "hermes-rawlog": (False, ("memory", "session_search"), True, True),
    "hermes-rawlog-hs": (False, ("memory", "log"), True, True),
    "hermes-hindsight": (False, ("memory",), False, True),  # the plugin's tools come in `memory`
    "hermes-hindsight-tuned": (False, ("memory",), False, True),
    "hermes-hindsight-lookup": (False, ("memory",), False, True),
    "hermes-hindsight-syncretain": (False, ("memory",), False, True),
    "hermes-hindsight-recall2k": (False, ("memory",), False, True),
}
# the Hindsight plugin's config on top of server and bank (the memory study's amb_hermes_hybrid)
# The plugin's note over recalled memories says "Do not call tools to look up information that is already
# present here", so the agent never searches by itself. -lookup swaps it (the plugin's recall_prompt_preamble
# setting) for the same ask the raw-log set-up gets: check the customer and later updates before acting.
LOOKUP_PREAMBLE = (
    "# Hindsight Memory (persistent cross-session context)\n"
    "These memories were recalled for this message; they may miss what matters. Before acting, use "
    "hindsight_recall to check what you know about the customer and the people involved, the policies and "
    "rules that may apply, and whether later updates changed earlier facts or rules.")
HINDSIGHT = {"hermes-hindsight": {"recall_sync": True}, "hermes-hindsight-tuned": {"recall_sync": True},
             "hermes-hindsight-lookup": {"recall_sync": True, "recall_prompt_preamble": LOOKUP_PREAMBLE},
             "hermes-hindsight-syncretain": {"recall_sync": True, "retain_async": False},
             "hermes-hindsight-recall2k": {"recall_sync": True, "recall_max_tokens": 2048}}
# the bank's own settings, set before the stream starts: what to keep from each conversation and what
# to learn across them, written for a help desk (no rule, customer or answer of this stream is in them)
BANK_CONFIG = {"hermes-hindsight-tuned": {
    "default_timezone": "Europe/Berlin",  # the help desk's own: tickets and announcements give Berlin times
    "retain_mission": (
        "This bank is the memory of a help-desk triage agent. Conversations are tickets: the ticket, the agent's "
        "first answer, then the support lead's resolution with the right answer and why. From each, extract few "
        "facts:\n"
        "- one fact for the ticket: its id, date, customer and the problem in a few plain words (the symptoms);\n"
        "- one fact for the resolution: category, priority, team, duplicate or not, WITH its reason in the same "
        "fact, saying whether the reason holds only for this customer (their plan, contract or own arrangement) "
        "or for everyone (the cause of a recurring problem and the team that fixes it, a team change, a policy);\n"
        "- one fact per rule the support lead states (in a resolution or an announcement), with the day it starts "
        "or ends exactly as stated.\n"
        "Do not extract the agent's first answer, whether it was right, or that it was corrected. Do not extract "
        "the customer's story: who else is affected by name, what they tried, file names, greetings, signatures."),
    "observations_mission": (
        "This bank is a help desk's memory. Its observations are the rules the support lead STATES, in an "
        "announcement or as the reason in a resolution: a customer's plan or contract and what it changes, a "
        "customer's own arrangement, the cause of a recurring problem and the team that fixes it, a team change, "
        "a policy. One observation per rule, naming its subject, copied as stated with its dates. Never infer or "
        "generalise a rule from one ticket's labels. Keep subjects apart: never merge rules about different "
        "customers, problems or teams. When a stated rule changes, say what holds now and from which date, and "
        "keep the earlier rule as history.\n"
        "A fact about one ticket is kept as one short observation that copies the resolution fact's own words "
        "(ticket id, customer, date, problem, labels, reason); take labels only from the support lead's "
        "resolution, never from the agent's answer, and add a ticket only once."),
}}
# Hatchery's raw-log prompt (clavia-labs/agent-memory-benchmarks, sessions.ts), as the memory study
# uses it, with "the user's apps" -> "the ticket queue" and "app tools" -> "answer format".
RAWLOG_PROMPT = (
    "You have access to the ticket queue and past session logs. Each past session is stored verbatim and searchable.\n"
    "Before acting on the user's request, search the user's past sessions using session_search to check relevant "
    "preferences, contacts, dates, policies, and any updates.\n"
    "Always check whether later sessions updated earlier facts or rules, then complete the request accurately "
    "using the answer format."
)
HS_RAWLOG_PROMPT = RAWLOG_PROMPT.replace("using session_search", "using mcp__log__session_search")
assert HS_RAWLOG_PROMPT != RAWLOG_PROMPT
HS_SESSIONS = Path(__file__).resolve().parents[3] / "dolphinbench" / "harness" / "hs_sessions_mcp.py"
# Hermes' default deferred tools minus session_search, as in the memory study (setups.py DEFER).
DEFER = ["computer_use", "image_generate", "todo_list", "process_manage", "cronjob_manage", "browser_vault",
         "text_to_speech", "manage_connections", "drive_preview", "gui_tour", "desktop_preview", "annotate_preview",
         "manage_catalog", "show_tip", "desktop_project", "close_terminal", "set_theme", "read_terminal",
         "read_window_below", "focus_pane"]
# $ per 1M tokens, Anthropic list price (base tier, prompts under 100K tokens).
PRICES = {"claude-haiku-5-5": {"input": 0.10, "cache_read": 0.01, "cache_write": 0.125, "output": 0.50}}
MEMORY_TOOLS = ("memory", "session_search")  # plus every hindsight_* tool
USAGE_KEYS = ("api_call_count", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")
TIMEOUT_S = 600


def _stamp(e: dict) -> str:
    return tb.when(e).strftime("%A %-d %B %Y, %H:%M")


def ticket_prompt(t: dict) -> str:
    return (f"Ticket {t['id']}, received {_stamp(t)}\nCustomer: {t['customer']}\nReporter: {t['reporter']}\n"
            f"Subject: {t['subject']}\n\n{t['body']}\n\nTriage this ticket. Reply with only the JSON object.")


def announcement_prompt(a: dict) -> str:
    return f"Announcement from the support lead, {_stamp(a)}:\n{a['text']}\n\nReply with: noted."


TZ = "Europe/Berlin"  # the help desk's clock; every event's date and time is in it
CLOCK_DIR = Path(os.path.expanduser("~/.cache/amb/triage-clock"))
CLOCK_HOOK = """# Shift this Python's wall clock to TRIAGE_NOW (ISO time), ticking from there; TLS and monotonic
# clocks stay real. AMB's triage mode runs each Hermes turn at its event's own time.
import os
if os.environ.get("TRIAGE_NOW"):
    import time_machine
    time_machine.travel(os.environ["TRIAGE_NOW"], tick=True).start()
"""


def _clock_dir(python: str) -> Path:
    """A PYTHONPATH entry whose sitecustomize moves Hermes' clock to the event's time, so Hermes, its
    session store and the Hindsight plugin all date a ticket when it arrived, not when the run
    happens. time-machine is installed there for Hermes' own Python."""
    if not (CLOCK_DIR / "time_machine").exists():
        subprocess.run(["uv", "pip", "install", "--python", python, "--target", str(CLOCK_DIR), "time-machine==3.6.0"],
                       check=True, capture_output=True)
    (CLOCK_DIR / "sitecustomize.py").write_text(CLOCK_HOOK)
    return CLOCK_DIR


def _hs_key() -> str:
    return os.environ.get("HS_KEY_TRIAGE") or os.environ.get("HINDSIGHT_HTTP_KEY", "")


class _Hermes:
    """One set-up's Hermes homes and turns."""

    def __init__(self, arm: str, model: str, reasoning: str):
        self.arm = arm
        self.builtin, self.toolsets, self.rawlog, self.remembers = ARMS[arm]
        self.trace: Path | None = None
        self.model, self.reasoning = model, reasoning
        self.bin = os.environ.get("HERMES_BIN", "hermes")
        self.home: Path | None = None
        self.gateway: subprocess.Popen | None = None
        self.hindsight = HINDSIGHT.get(arm)
        self.bank, self.hs = "", None
        self.hslog = None
        if arm == "hermes-rawlog-hs":
            import importlib.util
            spec = importlib.util.spec_from_file_location("hs_sessions_mcp", HS_SESSIONS)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self.hslog = mod.HS(os.environ["HINDSIGHT_HTTP_URL"], _hs_key(),
                                os.environ.get("TRIAGE_BANK") or f"amb-hslog-triage-{uuid.uuid4().hex[:8]}")
            self.hslog.setup_bank()
            self.bank = self.hslog.bank
        if self.hindsight is not None:
            # TRIAGE_BANK: continue in an existing bank (with TRIAGE_SKIP_TICKETS) instead of a new one
            self.bank = os.environ.get("TRIAGE_BANK") or f"triage-{arm}-{uuid.uuid4().hex[:8]}"
            key = self.key = _hs_key()
            self.hs = httpx.Client(base_url=os.environ["HINDSIGHT_HTTP_URL"].rstrip("/"), timeout=60,
                                   headers={"Authorization": f"Bearer {key}"} if key else {})

    def configure_bank(self) -> None:
        """Set this set-up's bank settings (BANK_CONFIG) before anything is stored."""
        updates = BANK_CONFIG.get(self.arm)
        if self.hs is None or not updates:
            return
        self.hs.put(f"/v1/default/banks/{self.bank}", json={}).raise_for_status()
        self.hs.patch(f"/v1/default/banks/{self.bank}/config", json={"updates": updates}).raise_for_status()

    def new_home(self) -> None:
        self.clock = _clock_dir(str(Path(shutil.which(self.bin) or self.bin).parent / "python"))
        home = Path(tempfile.mkdtemp(prefix="amb-triage-"))
        (home / "work").mkdir()
        system = tb.handbook() + ("\n\n" + (HS_RAWLOG_PROMPT if self.hslog else RAWLOG_PROMPT) if self.rawlog else "")
        mem = "true" if self.builtin else "false"
        (home / "config.yaml").write_text(
            f"model:\n  default: {self.model}\n  provider: anthropic\n"
            # use only the token we pass: never borrow (and refresh, logging out) the user's Claude Code login
            "auth:\n  adopt_external_logins: false\n"
            f"tools:\n  tool_search:\n    defer: {json.dumps(DEFER)}\n"
            # rawlog-hs: Hermes defers MCP tools behind tool_search; the raw log's session_search is shown up
            # front, so this one is too (its only other toolset, memory, is empty with built-in memory off)
            + ("    enabled: \"off\"\n" if self.hslog else "")
            + f"memory:\n  memory_enabled: {mem}\n  user_profile_enabled: {mem}\n"
            + ("  provider: hindsight\nlogging:\n  level: DEBUG\n  max_size_mb: 2000\n" if self.hindsight is not None else "")
            + (f"mcp_servers: {json.dumps(self._hslog_server())}\n" if self.hslog else "")
            + f"agent:\n  system_prompt: {json.dumps(system)}\n"  # JSON is valid YAML
            "  api_max_retries: 8\n  retry_rate_limits_until_success: true\n")
        env_file = home / ".env"
        # the log server's key comes from .env (never kept in a trace), not from config.yaml
        env_file.write_text(f"CLAUDE_CODE_OAUTH_TOKEN={os.environ['CLAUDE_CODE_OAUTH_TOKEN']}\n"
                            + (f"AMB_HSLOG_KEY={self.hslog.key}\n" if self.hslog else ""))
        env_file.chmod(0o600)
        if self.hindsight is not None:
            plugin = Path(os.path.expanduser(os.environ.get("TRIAGE_PLUGIN_DIR", "~/.hermes/plugins/hindsight")))
            # copy=fresh mtimes: macOS' nightly cleanup deletes files in $TMPDIR that look days old
            shutil.copytree(plugin, home / "plugins" / "hindsight", copy_function=shutil.copy,
                            ignore=shutil.ignore_patterns(".venv", "tests", "__pycache__", ".*_cache"))
            (home / "hindsight").mkdir()
            cfg = home / "hindsight" / "config.json"
            cfg.write_text(json.dumps({"mode": "local_external", "api_url": str(self.hs.base_url),
                                       "api_key": self.key,
                                       "bank_id": self.bank, **self.hindsight}))
            cfg.chmod(0o600)
        self.home = home
        # the first start of a plugin home builds its dependency environment: minutes, not seconds
        self._start_gateway(timeout=1800 if self.hindsight is not None else 300)

    def _hslog_server(self) -> dict:
        # mcp 1.x: the server uses its low-level decorator API, which mcp 2 (Hermes' own environment) dropped
        uv = shutil.which("uv") or "uv"
        return {"log": {"command": uv, "args": ["run", "--no-project", "--quiet", "--with", "mcp==1.30.0", "python",
                                                str(HS_SESSIONS), "serve", "--kind", "hermes"],
                        "env": {"HS_URL": self.hslog.url, "HS_KEY": "${AMB_HSLOG_KEY}", "HS_BANK": self.hslog.bank},
                        "tools": {"resources": False, "prompts": False}}}

    def log_event(self, sid: str, turns: list[tuple[str, str, datetime]]) -> None:
        """rawlog-hs: one event's conversation into its Hindsight session, dated when it happened."""
        if self.hslog is None:
            return
        self.hslog.append(sid, [{"id": f"{sid}-{i}", "role": role, "content": text,
                                 "timestamp": at.replace(tzinfo=ZoneInfo(TZ)).isoformat()}
                                for i, (role, text, at) in enumerate(turns)])

    def _env(self, now: datetime | None = None) -> dict:
        env = {**os.environ, "HERMES_HOME": str(self.home), "HERMES_TIMEZONE": TZ}
        if now is not None:
            env["TRIAGE_NOW"] = now.replace(tzinfo=ZoneInfo(TZ)).isoformat()
            env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(self.clock), env.get("PYTHONPATH"))))
        return env

    def _start_gateway(self, timeout: float = 300, now: datetime | None = None) -> None:
        """Start the home's gateway and wait until it answers, so its start-up is not timed. Hermes runs
        every turn in the gateway, so a gateway started with `now` runs its turns at that time."""
        log = open(self.home / "gateway-amb.log", "ab")
        self.gateway = subprocess.Popen([self.bin, "gateway", "run", "--quiet", "--idle-exit"], env=self._env(now), stdout=log,
                         stderr=log, stdin=subprocess.DEVNULL, start_new_session=True, cwd=self.home / "work")
        deadline = time.time() + timeout
        while time.time() < deadline:
            r = subprocess.run([self.bin, "gateway", "status"], env=self._env(), capture_output=True, text=True, check=False)
            if "Gateway is running" in r.stdout:
                return
            time.sleep(2)
        raise RuntimeError(f"Hermes gateway did not start in {self.home}")

    def turn(self, prompt: str, now: datetime, sid: str | None = None, retried: bool = False) -> tuple[str, str]:
        """One `hermes -z` call run at `now` (the event's time, Europe/Berlin); returns (reply, session id)."""
        assert self.home is not None
        usage = self.home / f"usage-{uuid.uuid4().hex[:8]}.json"
        cmd = [self.bin, "-z", prompt, "-t", ",".join(self.toolsets), "--reasoning", self.reasoning,
               "--usage-file", str(usage)]
        if sid:
            cmd += ["--resume", sid]
        proc = subprocess.run(cmd, env=self._env(now), capture_output=True, text=True, timeout=TIMEOUT_S, cwd=self.home / "work", check=False)
        u = json.loads(usage.read_text()) if usage.exists() else {}
        usage.unlink(missing_ok=True)
        if proc.returncode != 0 and "Gateway starting" in (proc.stderr + str(u.get("failure"))) and not retried:
            # The gateway said it was up but did not take the turn: start it again and retry once.
            self.stop_gateway()
            self._start_gateway(now=now)
            return self.turn(prompt, now, sid, retried=True)
        if proc.returncode != 0 or u.get("failed"):
            raise RuntimeError(f"hermes failed (exit {proc.returncode}): {(u.get('failure') or proc.stderr)[-600:]}")
        return proc.stdout.strip(), sid or u.get("session_id", "")

    def check_clock(self, sid: str, day: str) -> None:
        """Fail the run if the turn ran on another day than the event's (a gateway on an old clock)."""
        with contextlib.closing(sqlite3.connect(self.home / "state.db")) as db:
            ts = db.execute("select min(timestamp) from messages where session_id=?", (sid,)).fetchone()[0]
        ran = datetime.fromtimestamp(ts, ZoneInfo(TZ)).date().isoformat()
        if ran != day:
            raise RuntimeError(f"the turn ran on {ran}, not on the event's day {day}: a gateway with an old clock answered")

    def session_stats(self, sid: str) -> dict:
        """Tokens, priced cost and memory tool calls of one session, from Hermes' own store."""
        with sqlite3.connect(self.home / "state.db") as db:
            row = db.execute(f"select {', '.join(f'sum({k})' for k in USAGE_KEYS)} from session_model_usage "
                             "where session_id=?", (sid,)).fetchone()
            calls = db.execute("select tool_calls from messages where session_id=? and role='assistant'",
                               (sid,)).fetchall()
        u = {k: int(v or 0) for k, v in zip(USAGE_KEYS, row)}
        p = PRICES[self.model]
        cost = (u["input_tokens"] * p["input"] + u["cache_read_tokens"] * p["cache_read"]
                + u["cache_write_tokens"] * p["cache_write"] + u["output_tokens"] * p["output"]) / 1e6
        names = [(tc.get("function") or {}).get("name", "") for (raw,) in calls for tc in json.loads(raw or "[]")]
        return {**u, "cost_usd": round(cost, 6), "tools": names,
                "memory_calls": sum(n in MEMORY_TOOLS or n.startswith(("hindsight_", "mcp__log__", "mcp_log_")) for n in names)}

    def log_size(self) -> int:
        log = self.home / "logs" / "agent.log"
        return log.stat().st_size if log.exists() else 0

    def auto_recalls(self, offset: int) -> int:
        """The plugin's automatic recalls since `offset`, from its DEBUG lines in agent.log (never
        rotated: max_size_mb is set far above a stream's log; Hermes' default rotates at 5 MB)."""
        log = self.home / "logs" / "agent.log"
        if not log.exists():
            return 0
        with open(log, "rb") as f:
            f.seek(offset if offset <= log.stat().st_size else 0)
            return f.read().decode(errors="replace").count("Recall: returned ")

    def _ops(self, status: str = "") -> int:
        # the operations list, not /stats: the server's stats can lag minutes behind
        for _ in range(20):  # a rate limit is the server asking to slow down, never a reason to stop the run
            r = self.hs.get(f"/v1/default/banks/{self.bank}/operations",
                            params={"limit": 1, **({"status": status} if status else {})})
            if r.status_code != 429:
                break
            time.sleep(15)
        return 0 if r.status_code == 404 else int(r.raise_for_status().json().get("total", 0))

    def wait_bank(self, before: int, arrive_s: float = 120, timeout: float = 900) -> int:
        """Wait until the bank has received this event's save and finished every operation on it;
        returns the bank's operation count. A stream's tickets are minutes apart in real life."""
        start = time.time()
        while time.time() < start + timeout:
            total = self._ops()
            if total > before and not (self._ops("pending") or self._ops("processing")):
                return total
            if total <= before and time.time() > start + arrive_s:
                raise RuntimeError(f"bank {self.bank}: nothing saved after {arrive_s}s")
            time.sleep(2)
        raise RuntimeError(f"bank {self.bank}: still busy after {timeout}s")

    def memory_files(self) -> dict:
        mem = self.home / "memories" if self.home else None
        return {p.name: p.read_text() for p in sorted(mem.glob("*.md"))} if mem and mem.exists() else {}

    def stop_gateway(self) -> None:
        """Stop the gateway this run started (never a pid read from the home's lock files: with a
        restart per event, a stale pid there can belong to any other process by then)."""
        gw, self.gateway = self.gateway, None
        if gw is not None and gw.poll() is None:
            gw.terminate()
            try:
                gw.wait(60)
            except subprocess.TimeoutExpired:
                gw.kill()
                gw.wait()
        # `hermes -z` starts a gateway of its own when it finds none (ours can idle-exit during a long
        # bank wait), and that one keeps the clock of the event it started at: every later turn would run
        # on that old date. Stop whatever still holds files in this home (only this run's processes do).
        for sig in (signal.SIGTERM, signal.SIGKILL):
            pids = self._home_pids()
            for pid in pids:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, sig)
            for _ in range(30):
                if not self._home_pids():
                    return
                time.sleep(1)

    def _home_pids(self) -> set[int]:
        if self.home is None:
            return set()
        r = subprocess.run(["lsof", "-t", "+d", str(self.home), "+d", str(self.home / "logs"), "+d", str(self.home / "work")],
                           capture_output=True, text=True, check=False)
        return {int(x) for x in r.stdout.split()} - {os.getpid()}

    def close(self) -> None:
        """Stop the home's gateway, keep the trace and remove the home."""
        if self.home is None:
            return
        self.stop_gateway()
        try:
            self._keep_trace()
        finally:  # the home goes even when the trace cannot be kept
            if not os.environ.get("TRIAGE_KEEP_HOMES"):
                shutil.rmtree(self.home, ignore_errors=True)
            self.home = None

    def _keep_trace(self) -> None:
        """Copy what shows how each ticket was decided (sessions with their tool calls, the agent log
        with every model request, the notes) out of the home; never .env, auth.json or the plugin's
        config.json, which hold the secrets. A copy that still contains a secret is removed."""
        dest = Path(os.environ.get("TRIAGE_TRACE_DIR", "outputs/triage/traces")) / \
            f"{self.arm}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
        dest.mkdir(parents=True)
        for name in ("state.db", "config.yaml", "logs", "memories", "sessions"):
            src = self.home / name
            if src.is_dir():
                shutil.copytree(src, dest / name)
            elif src.exists():
                shutil.copy2(src, dest / name)
        secrets = [v.encode() for v in (os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"), os.environ.get("HINDSIGHT_HTTP_KEY"), _hs_key()) if v]
        leaked = [f for f in dest.rglob("*") if f.is_file() and any(x in f.read_bytes() for x in secrets)]
        if leaked:
            shutil.rmtree(dest)
            raise RuntimeError(f"trace not kept: a secret is in {[str(f.relative_to(dest)) for f in leaked]}")
        self.trace = dest


def skip_tickets(events: list[dict], n: int) -> list[dict]:
    """The stream after its first n tickets and the announcements before them (TRIAGE_SKIP_TICKETS: an
    earlier run already stored those in TRIAGE_BANK)."""
    if n <= 0:
        return events
    seen = 0
    for i, e in enumerate(events):
        seen += e["type"] != "announcement"
        if seen == n:
            return events[i + 1:]
    return []


def run_stream(arm: str, split: str, max_tickets: int | None, model: str, reasoning: str) -> dict:
    events = tb.stream(split)
    # TRIAGE_BANK_WAIT=idle (default): before the next event, wait until the bank has stored and
    # consolidated this one. =background: don't wait, as in real use (real tickets are minutes apart);
    # each ticket records how many bank operations were still running when it started.
    background = os.environ.get("TRIAGE_BANK_WAIT", "idle") == "background"
    agent = _Hermes(arm, model, reasoning)
    agent.configure_bank()
    rows: list[dict] = []
    other = {"announcements": 0, "cost_usd": 0.0, "seconds": 0.0, "bank_wait_s": 0.0}
    ops = 0
    t_start = time.perf_counter()
    try:
        for e in skip_tickets(events, int(os.environ.get("TRIAGE_SKIP_TICKETS", "0"))):  # grading still sees all events
            if max_tickets is not None and len(rows) >= max_tickets:
                break
            if agent.home is None:
                agent.new_home()
            # Hermes runs every turn in the home's gateway: restart it at this event's time (not timed)
            agent.stop_gateway()
            agent._start_gateway(now=tb.when(e))
            if e["type"] == "announcement":
                if not agent.remembers:
                    continue  # nothing would keep it
                t0 = time.perf_counter()
                reply, sid = agent.turn(announcement_prompt(e), tb.when(e))
                agent.log_event(sid, [("user", announcement_prompt(e), tb.when(e)), ("assistant", reply, tb.when(e))])
                other["announcements"] += 1
                other["seconds"] += time.perf_counter() - t0
                other["cost_usd"] += agent.session_stats(sid)["cost_usd"]
                if agent.hs is not None and not background:
                    t0 = time.perf_counter()
                    ops = agent.wait_bank(ops)
                    other["bank_wait_s"] += time.perf_counter() - t0
                continue
            busy = (agent._ops("pending") + agent._ops("processing")) if agent.hs is not None and background else None
            log_at = agent.log_size()
            t0 = time.perf_counter()
            at = tb.when(e)
            reply, sid = agent.turn(ticket_prompt(e), at)
            agent.check_clock(sid, e["date"])
            convo = [("user", ticket_prompt(e), at), ("assistant", reply, at)]
            answer = tb.parse_answer(reply)
            if answer is None:  # one repair turn
                repair = "Your reply was not a JSON object. Reply with only the JSON object, nothing else."
                reply, _ = agent.turn(repair, at, sid)
                convo += [("user", repair, at), ("assistant", reply, at)]
                answer = tb.parse_answer(reply)
            seconds = time.perf_counter() - t0
            recalls = agent.auto_recalls(log_at)  # the ticket turn's only, before the resolution's
            fields = tb.grade(e, answer, events)
            if agent.remembers:
                res_at = at + timedelta(minutes=2)
                noted, _ = agent.turn(tb.resolution(e) + "\n\nReply with: noted.", res_at, sid)
                agent.log_event(sid, [*convo, ("user", tb.resolution(e) + "\n\nReply with: noted.", res_at),
                                      ("assistant", noted, res_at)])
            bank_wait = 0.0
            if agent.hs is not None and not background:
                t1 = time.perf_counter()
                ops = agent.wait_bank(ops)
                bank_wait = time.perf_counter() - t1
            stats = agent.session_stats(sid)
            rows.append({"id": e["id"], "date": e["date"], "kind": e["kind"], "needs": e["needs"],
                         "answer": answer, "raw": None if answer else reply[-400:], "gold": e["gold"],
                         "fields": fields, "correct": all(fields.values()), "seconds": round(seconds, 2),
                         "auto_recalls": recalls, "bank_wait_s": round(bank_wait, 1), "bank_busy_at_start": busy,
                         **{k: stats[k] for k in ("cost_usd", "memory_calls", "tools", *USAGE_KEYS)}})
        if agent.hs is not None and background:
            ops = agent.wait_bank(ops)  # let the last saves land, so the bank's final state is complete
        memory_files = agent.memory_files()
    finally:
        agent.close()
    n = len(rows)
    acc = sum(r["correct"] for r in rows) / n if n else 0.0
    return {"arm": arm, "split": split, "model": model, "reasoning": reasoning, "tickets": rows,
            "accuracy": round(acc, 4), "announcements": other["announcements"],
            "cost_usd": round(sum(r["cost_usd"] for r in rows) + other["cost_usd"], 4),
            "wall_s": round(time.perf_counter() - t_start, 1), "memory_files": memory_files,
            "bank": agent.bank or None, "trace": str(agent.trace) if agent.trace else None, "bank_operations": ops,
            "bank_wait_s": round(other["bank_wait_s"] + sum(r["bank_wait_s"] for r in rows), 1)}


class TriageMode(ResponseMode):
    name = "triage"
    description = "A Hermes agent triages a whole triagebench stream; the provider name picks its memory set-up."

    def __init__(self) -> None:
        self._model = os.environ.get("TRIAGE_MODEL", "claude-haiku-5-5")
        self._reasoning = os.environ.get("TRIAGE_REASONING", "high")

    @property
    def llm_id(self) -> str | None:
        return f"hermes:{self._model}:{self._reasoning}"

    def answer(self, query: str, memory: MemoryProvider, task_type: str = "triage", user_id: str | None = None) -> AnswerResult:
        raise NotImplementedError("triage needs the query meta (split); the runner calls async_answer")

    def answer_from_context(self, query: str, context: str, task_type: str = "triage") -> AnswerResult:
        raise NotImplementedError("triage runs the agent; --skip-retrieval is not supported")

    async def async_answer(self, query: str, memory: MemoryProvider, task_type: str = "triage",
                           user_id: str | None = None, meta: dict | None = None) -> AnswerResult:
        if memory.name not in ARMS:
            raise ValueError(f"triage has no set-up for memory provider '{memory.name}'. Available: {list(ARMS)}")
        if self._model not in PRICES:
            raise ValueError(f"no price for {self._model}; add it to PRICES")
        limit = os.environ.get("TRIAGE_TICKETS")
        result = await asyncio.to_thread(run_stream, memory.name, (meta or {})["split"],
                                         int(limit) if limit else None, self._model, self._reasoning)
        return AnswerResult(answer=f"accuracy={result['accuracy']:.3f} over {len(result['tickets'])} tickets",
                            reasoning="", context=f"arm={memory.name}",
                            retrieve_time_ms=result["wall_s"] * 1000, raw_response=result)
