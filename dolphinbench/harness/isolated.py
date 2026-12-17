"""One DolphinBench test, isolated: Hermes runs in its own container through AMB's shared Hermes runner
(`src/memory_bench/agents/hermes.py`), with the test's simulated apps and nothing else.

What enters the container: DolphinBench's app server (`mock_mcp/` and the one settings module it
imports), this test's app files (initial state, tool scope, workspace), and the memory set-up's own
store. Never the tests, answers, graders, histories or other runs. Grading runs here, on the app
calls copied back out, with DolphinBench's own grader.

Run with the fork's environment (`run.py` prepares it); imports AMB's runner from `src/`.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run  # noqa: E402  (the pinned fork)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from memory_bench.agents import hermes  # noqa: E402

APPS = "/home/agent/dolphinbench-apps"   # the app server, in the container
TEST = "/home/agent/test"   # this test's app files, in the container
LOG = "/home/agent/log"   # rawlog-log: the log server and the persona's log
TOOLSETS = ["hermes-cli", "dolphinbench-apps"]


def _rehome(value, local: dict[str, str]):
    """Point host paths in the app server's command/env at their copies in the container."""
    if isinstance(value, str):
        for src, dst in local.items():
            value = value.replace(src, dst)
        return value
    if isinstance(value, list):
        return [_rehome(v, local) for v in value]
    if isinstance(value, dict):
        return {k: _rehome(v, local) for k, v in value.items()}
    return value


def run_test(persona: str, test_id: str, memory: hermes.Memory, model: str) -> dict:
    sys.path.insert(0, str(run.CHECKOUT / "tools"))
    sys.path.insert(0, str(run.CHECKOUT))
    import hindsight_smoke as smoke  # the fork's driver: app setup, story clock, grading
    from harness.dataset import load_test
    from harness.runner import Runner

    spec = load_test(run.CHECKOUT / "tests" / persona / f"{test_id}.yaml")
    with tempfile.TemporaryDirectory(prefix=f"amb-db-{test_id}-") as raw:
        runner = Runner.__new__(Runner)
        runner.release, runner.directory, runner.release_root = smoke.RELEASE, Path(raw), run.CHECKOUT
        runner.adapter = type("A", (), {"app_python": "/opt/apps-venv/bin/python"})()
        apps = runner._apps("tests", persona, test_id, spec)
        apps["env"].update(smoke.story_clock(spec))
        apps["env"]["DOLPHINBENCH_PERSONA"] = persona
        test_dir = Path(apps["env"]["DOLPHINBENCH_STATE_PATH"]).parent
        apps = _rehome(apps, {str(test_dir): TEST, str(run.CHECKOUT): APPS})
        server = Path(raw) / "server"   # the app server alone: mock_mcp + the settings module it imports
        (server / "harness").mkdir(parents=True)
        (server / "harness" / "__init__.py").write_text("")
        (server / "harness" / "environment.py").write_text((run.CHECKOUT / "harness" / "environment.py").read_text())
        servers = {"dolphinbench-apps": {**apps, "tools": {"resources": False, "prompts": False}}}
        files = {f"{APPS}/mock_mcp": run.CHECKOUT / "mock_mcp", f"{APPS}/harness": server / "harness", TEST: test_dir}
        if memory.setup == "rawlog-log":   # Hatchery's raw log: its log tools over the persona's user messages
            servers["log"] = {"command": "/opt/apps-venv/bin/python", "args": [f"{LOG}/log_mcp.py", "serve", "--db", f"{LOG}/log.db"],
                              "tools": {"resources": False, "prompts": False}}
            files[f"{LOG}/log_mcp.py"] = Path(__file__).resolve().parent / "log_mcp.py"
            files[f"{LOG}/log.db"] = memory.store
        if memory.setup == "rawlog-hs":   # the same log, on Hindsight: its session search over the persona's messages
            servers["log"] = {"command": "/opt/apps-venv/bin/python", "args": [f"{LOG}/hs_sessions_mcp.py", "serve", "--kind", "log"],
                              "env": {"HS_URL": memory.hindsight_url, "HS_KEY": memory.hindsight_key, "HS_BANK": memory.bank},
                              "tools": {"resources": False, "prompts": False}}
            files[f"{LOG}/hs_sessions_mcp.py"] = Path(__file__).resolve().parent / "hs_sessions_mcp.py"
        result = hermes.run(hermes.Run(
            prompt=f"[{spec['narrative_anchor_date']}] {spec['test']}", model=model, memory=memory,
            # Hatchery's loop has only the app and log tools: no files, terminal or code to dig the log out with
            toolsets=["dolphinbench-apps", "log"] if memory.setup in ("rawlog-log", "rawlog-hs") else (
                os.environ["AMB_TOOLSETS"].split(",") if os.environ.get("AMB_TOOLSETS") else TOOLSETS),
            mcp_servers=servers, files=files,
            env=smoke.story_clock(spec)),
            collect=[f"{TEST}/calls.jsonl"])
        log = result.collected.get(f"{TEST}/calls.jsonl")
        calls = smoke.load_tool_calls(log) if log else []
    config = dict(spec["grade"]["config"])
    assertions = config.get("assertions", [])
    config["assertions"] = [x for x in assertions if "judge" not in x["type"]]
    # a test graded only by the judge has no exact checks left; DolphinBench's grader refuses an empty
    # list, so it waits for the judge alone (passed=None below)
    grade = smoke.grade_tool_trace(calls, config, spec["test"]) if config["assertions"] else {"passed": True, "checks": []}
    return {
        "id": test_id, "persona": persona, "setup": memory.setup, "model": model,
        "exit": result.exit, "answer": result.reply, "stderr": result.stderr, "seconds": result.seconds,
        "usage": result.usage, "memory_calls": result.memory_calls,
        "agent_tools": [c["name"] for c in result.tool_calls], "tool_trace": result.tool_calls,
        "tools_called": [c.get("tool") for c in calls],
        "passed_deterministic": grade.get("passed"),
        # a test with judge checks is decided only once they are graded (from "calls", no rerun)
        "passed": grade.get("passed") if len(assertions) == len(config["assertions"]) else (
            False if not grade.get("passed") else None),
        "judge_checks": [x for x in assertions if "judge" in x["type"]],
        "calls": calls, "checks": grade.get("checks", grade.get("assertions")),
        "transcript": result.transcript, "hs_extra": os.environ.get("AMB_HS_EXTRA", ""),
        "hs_prompt": os.environ.get("AMB_HS_PROMPT", ""), "hs_plugin": os.environ.get("AMB_HS_PLUGIN_DIR", ""),
        "toolsets": os.environ.get("AMB_TOOLSETS", ""), "tool_search": os.environ.get("AMB_TOOL_SEARCH", ""),
        "prompt_suffix": os.environ.get("AMB_PROMPT_SUFFIX", ""),
        "upstream_sha": run.UPSTREAM_SHA, "hermes_image": os.environ.get("AMB_HERMES_IMAGE", "amb-hermes"),
    }


def memory_from_env(setup: str, persona: str, model: str, bank: str) -> hermes.Memory:
    """The set-up's memory: Hindsight bank and key, raw-log store or default home, from AMB_DOLPHIN_STORES."""
    stores = Path(os.environ.get("AMB_DOLPHIN_STORES", run.CACHE / "memstudy"))
    # one Hindsight key per set-up, so the dev dashboard bills each set-up's reads separately
    per_setup = {"hindsight-context": "HS_KEY_DOLPHIN_INJECT", "hindsight-hybrid": "HS_KEY_DOLPHIN_HYBRID"}
    key = os.environ.get(per_setup.get(setup, ""), "") or os.environ.get("HINDSIGHT_HTTP_KEY", "")
    return hermes.Memory(
        setup=setup, bank=bank or (f"amb-hslog-{persona}" if setup == "rawlog-hs" else ""), hindsight_url=os.environ.get("HINDSIGHT_HTTP_URL", ""), hindsight_key=key,
        store=stores / f"rawlog-{persona}" / "state.db" if setup == "rawlog" else (
            stores / f"log-{persona}.db" if setup == "rawlog-log" else None),
        home=stores / f"default-{persona}-{model}" / "profiles" / "replay" if setup == "default" else None)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--persona", required=True)
    ap.add_argument("--test-id", required=True)
    ap.add_argument("--setup", choices=hermes.SETUPS, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--bank", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = run_test(a.persona, a.test_id, memory_from_env(a.setup, a.persona, a.model, a.bank), a.model)
    Path(a.out).write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps({k: out[k] for k in ("id", "setup", "exit", "passed", "seconds", "memory_calls")}))
