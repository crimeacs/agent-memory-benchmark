"""DolphinBench response mode: run one DolphinBench test with Hermes, under the memory set-up --memory names.

- hermes-hindsight: Hermes with the Hindsight plugin as a user installs it, through `dolphinbench/harness/run.py`
  (the published-run reproduction, Codex login; DOLPHINBENCH_MODEL default gpt-5.6-luna there).
- the memory study's set-ups (hermes-hybrid = Hindsight plugin, hermes-rawlog-log = Hatchery's raw log, ...):
  one isolated container per test through `dolphinbench/harness/isolated.py`, then graded by
  `judge_haiku.py` (DolphinBench's judge prompts on Claude Haiku), whose `passed_proxy` is the verdict.

The memory provider is not called: it only names the set-up. Memory is loaded beforehand (dolphinbench/README.md).

Env: DOLPHINBENCH_BANK (the loaded bank, Hindsight set-ups), HINDSIGHT_HTTP_URL / HINDSIGHT_HTTP_KEY,
DOLPHINBENCH_MODEL (agent, default claude-haiku-5-5, the study's model), CLAUDE_CODE_OAUTH_TOKEN (agent and judge),
plus isolated.py's own: AMB_HS_EXTRA, AMB_HS_PROMPT, AMB_HS_PLUGIN_DIR, AMB_TOOLSETS, AMB_TOOL_SEARCH, AMB_DOLPHIN_STORES.
"""
import asyncio
import functools
import json
import os
import subprocess
import tempfile
from importlib import util
from pathlib import Path

from ..memory.base import MemoryProvider
from ..models import AnswerResult
from .base import ResponseMode

_REPO_ROOT = Path(__file__).resolve().parents[3]
_HARNESS = _REPO_ROOT / "dolphinbench" / "harness"
_RUN_PY = _HARNESS / "run.py"
# AMB memory name -> isolated.py set-up (agents/hermes.py SETUPS)
SETUPS = {"hermes-hybrid": "hindsight-hybrid", "hermes-inject": "hindsight-context", "hermes-rawlog-log": "rawlog-log", "hermes-rawlog-hs": "rawlog-hs",
          "hermes-rawlog": "rawlog", "hermes-default": "default", "hermes-none": "none"}


def _model() -> str:
    return os.environ.get("DOLPHINBENCH_MODEL", "claude-haiku-5-5")


@functools.cache
def _fork_env() -> dict:
    """The pinned fork and its environment (run.py's `ensure`); isolated.py and the judge run in it."""
    spec = util.spec_from_file_location("dolphinbench_harness", _RUN_PY)
    harness = util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    return {"python": str(harness.CHECKOUT / ".venv/bin/python"), "env": harness.ensure()}


def _sh(cmd: list[str], env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, cwd=str(_REPO_ROOT), env=env, check=False)


class DolphinBenchMode(ResponseMode):
    name = "dolphinbench"
    description = "Run one DolphinBench test: Hermes acts through simulated apps, reading memory through its set-up."

    @property
    def llm_id(self) -> str | None:
        return f"hermes:{_model()}:high"

    def answer(self, query: str, memory: MemoryProvider, task_type: str = "dolphinbench", user_id: str | None = None) -> AnswerResult:
        raise NotImplementedError("dolphinbench needs the query meta (persona, test id); the runner calls async_answer")

    def answer_from_context(self, query: str, context: str, task_type: str = "dolphinbench") -> AnswerResult:
        raise NotImplementedError("dolphinbench runs the agent; --skip-retrieval is not supported")

    async def async_answer(self, query: str, memory: MemoryProvider, task_type: str = "dolphinbench",
                           user_id: str | None = None, meta: dict | None = None) -> AnswerResult:
        meta = meta or {}
        if memory.name == "hermes-hindsight":
            result = await asyncio.to_thread(self._run_published, meta)
        elif memory.name in SETUPS:
            result = await asyncio.to_thread(self._run_isolated, meta, SETUPS[memory.name])
        else:
            raise ValueError(f"dolphinbench has no set-up for '{memory.name}': one of hermes-hindsight, {', '.join(SETUPS)}")
        used = result.get("usage") or {}
        result["meta"] = {"seconds": result.get("seconds"), "cost_usd": used.get("estimated_cost_usd"),
                          "input_tokens": used.get("input_tokens"), "output_tokens": used.get("output_tokens"),
                          "cache_read_tokens": used.get("cache_read_tokens"),
                          "cache_write_tokens": used.get("cache_write_tokens"), "memory_calls": result.get("memory_calls")}
        return AnswerResult(
            answer=result.get("answer", ""),
            reasoning=json.dumps({"tools_called": result.get("tools_called")}),
            context=f"arm={memory.name}",
            retrieve_time_ms=0.0,
            raw_response=result,
        )

    def _run_published(self, meta: dict) -> dict:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            out = Path(f.name)
        proc = _sh(["uv", "run", "python", str(_RUN_PY), "test", "--persona", meta["persona"],
                    "--test-id", meta["test_id"], "--bank", os.environ["DOLPHINBENCH_BANK"], "--out", str(out)])
        if proc.returncode != 0 or not out.stat().st_size:
            # a crashed test has no verdict; failing loudly keeps it from reading as a fail
            raise RuntimeError(f"DolphinBench test failed to run: {(proc.stderr or proc.stdout)[-1500:]}")
        result = json.loads(out.read_text())
        out.unlink()
        if result.get("error"):
            raise RuntimeError(f"DolphinBench test {meta['test_id']} crashed: {result['error']}")
        return result

    def _run_isolated(self, meta: dict, setup: str) -> dict:
        # Hermes' gateway can miss its start deadline on a loaded machine: the agent never ran, so run it again
        for attempt in range(3):
            try:
                return self._run_isolated_once(meta, setup)
            except RuntimeError as e:
                if "Gateway starting" not in str(e) or attempt == 2:
                    raise
        raise AssertionError

    def _run_isolated_once(self, meta: dict, setup: str) -> dict:
        fork = _fork_env()
        with tempfile.TemporaryDirectory(prefix="amb-dolphin-") as tmp:
            out = Path(tmp) / f"{meta['test_id']}.json"
            proc = _sh([fork["python"], str(_HARNESS / "isolated.py"), "--setup", setup, "--model", _model(),
                        "--bank", os.environ.get("DOLPHINBENCH_BANK", ""), "--persona", meta["persona"],
                        "--test-id", meta["test_id"], "--out", str(out)], fork["env"])
            if proc.returncode != 0 or not out.exists():
                raise RuntimeError(f"DolphinBench test failed to run: {(proc.stderr or proc.stdout)[-1500:]}")
            judge = _sh([fork["python"], str(_HARNESS / "judge_haiku.py"), tmp, "--workers", "1"], fork["env"])
            result = json.loads(out.read_text())
        if "passed_proxy" not in result:   # the agent crashed (judge_haiku skips it) or the judge failed
            raise RuntimeError(f"DolphinBench test {meta['test_id']} has no verdict: exit={result.get('exit')} "
                               f"{result.get('stderr', '')[-500:]} {(judge.stderr or judge.stdout)[-800:]}")
        return result
