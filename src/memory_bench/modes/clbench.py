"""CL-Bench response mode: run one CL-Bench rollout with the arm the memory provider names.

Memory in CL-Bench is built online, inside the rollout, so the provider is not called
here: it only selects which CL-Bench system runs (see `clbench/systems/_amb`):

  vanilla                -> amb_stateless               nothing carries over between questions
  claude-stock           -> amb_claude_stock            Claude Code as shipped, its auto memory on
  claude-stock-hindsight -> amb_claude_stock_hindsight  the same plus the Hindsight plugin
                                                         (HINDSIGHT_HTTP_URL / HINDSIGHT_HTTP_KEY)
  hermes-none|rawlog|default|inject|hybrid -> amb_hermes_*  the Hermes agent with five memory
                                                         set-ups (CLB_HERMES_MODEL, default gpt-6-luna)

Env: CLB_MODEL (agent model, default the arms' claude-sonnet-4-6). Auth: ANTHROPIC_API_KEY,
or CLAUDE_CODE_OAUTH_TOKEN (`claude setup-token`) to run on a Claude subscription.
"""
import asyncio
import json
import os
import subprocess
import tempfile
from pathlib import Path

from .base import ResponseMode
from ..memory.base import MemoryProvider
from ..models import AnswerResult

_REPO_ROOT = Path(__file__).resolve().parents[3]
_RUN_PY = _REPO_ROOT / "clbench" / "harness" / "run.py"

ARMS = {
    "vanilla": "amb_stateless",
    "claude-stock": "amb_claude_stock",
    "claude-stock-hindsight": "amb_claude_stock_hindsight",
    # Hermes' memory set-ups (clbench/systems/_amb/hermes.py); model: CLB_HERMES_MODEL
    "hermes-none": "amb_hermes_none",
    "hermes-rawlog": "amb_hermes_rawlog",
    "hermes-default": "amb_hermes_default",
    "hermes-inject": "amb_hermes_inject",
    "hermes-hybrid": "amb_hermes_hybrid",
    "hermes-rawlog-log": "amb_hermes_rawlog_log",  # Hatchery's published CL-Bench raw log
    "hermes-rawlog-hs": "amb_hermes_rawlog_hs",  # the same, stored in and searched on Hindsight sessions
}


class CLBenchMode(ResponseMode):
    name = "clbench"
    description = "Run one CL-Bench rollout; memory is built online by the arm the provider names."

    def __init__(self) -> None:
        self._model = os.environ.get("CLB_MODEL")
        self._hermes = False  # set once a Hermes arm runs; the label is read when results are saved

    @property
    def llm_id(self) -> str | None:
        if self._hermes:
            return f"hermes:{os.environ.get('CLB_HERMES_MODEL', 'gpt-6-luna')}:{os.environ.get('CLB_HERMES_REASONING', 'high')}"
        return f"claude-code:{self._model or 'claude-sonnet-4-6'}"

    def answer(self, query: str, memory: MemoryProvider, task_type: str = "clbench", user_id: str | None = None) -> AnswerResult:
        raise NotImplementedError("clbench needs the query meta (schedule, run index); the runner calls async_answer")

    def answer_from_context(self, query: str, context: str, task_type: str = "clbench") -> AnswerResult:
        raise NotImplementedError("clbench runs the agent; --skip-retrieval is not supported")

    async def async_answer(self, query: str, memory: MemoryProvider, task_type: str = "clbench",
                           user_id: str | None = None, meta: dict | None = None) -> AnswerResult:
        meta = meta or {}
        system = ARMS.get(memory.name)
        if system is None:
            raise ValueError(f"clbench has no arm for memory provider '{memory.name}'. Available: {list(ARMS)}")
        self._hermes = system.startswith("amb_hermes")
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            out = Path(f.name)
        cmd = ["uv", "run", "python", str(_RUN_PY), "--system", system, "--task", meta["task"],
               "--schedule", meta["schedule"], "--run-index", str(meta["run_index"]), "--out", str(out)]
        if self._model and not system.startswith("amb_hermes"):
            cmd += ["--model", self._model]
        # a rollout can crash before its first question (docker slow to start a container under
        # load); one crash would sink the whole run, so retry before giving up
        for _ in range(3):
            proc = await asyncio.to_thread(subprocess.run, cmd, capture_output=True, text=True, cwd=str(_REPO_ROOT))
            if proc.returncode == 0 and out.stat().st_size:
                break
        else:
            # a rollout that crashed has no score; failing loudly keeps it from reading as a 0
            raise RuntimeError(f"CL-Bench rollout failed ({system}): {(proc.stderr or proc.stdout)[-1500:]}")
        result = json.loads(out.read_text())
        out.unlink()
        return AnswerResult(
            answer=f"score={result['score']:.4f} accuracy={result['accuracy']:.3f}",
            reasoning=json.dumps({k: result[k] for k in ("score", "accuracy", "queries_per_correct", "stages")}),
            context=f"arm={system}",
            retrieve_time_ms=float(result.get("wall_s", 0.0)) * 1000,
            raw_response=result,
        )
