# Hindsight vs raw logs: study code

Code for the comparison of Hindsight and Hatchery's raw log ("The bitter lesson for agent memory") on DolphinBench and
CL Bench, both run in one real agent (Hermes) with one model (Claude Haiku 5.5: high reasoning on DolphinBench and TriageBench, medium on CL Bench).

- Raw log, served to Hermes over MCP: `dolphinbench/harness/log_mcp.py` (`--kind log` = Hatchery's `log.ts`,
  `--kind sessions` = `sessions.ts`), check: `dolphinbench/harness/test_log_mcp_sessions.py`
- DolphinBench in Hermes: `src/memory_bench/agents/hermes.py`, `dolphinbench/harness/isolated.py`, `agents/hermes/`
- Judges: `dolphinbench/harness/judge.py` (official), `judge_haiku.py` (Haiku proxy, writes `passed_proxy`)
- CL Bench arms: `clbench/systems/_amb/hermes.py` (`amb_hermes_rawlog_log` = Hatchery's raw log, `amb_hermes_hybrid` = Hindsight)
- Raw log on Hindsight sessions (`hermes-rawlog-hs`, all three benchmarks): `dolphinbench/harness/hs_sessions_mcp.py`
  serves the raw log's tools from Hindsight's session API (append, BM25 session search, read turns) instead of SQLite.
  The bank stores chunks only (`retain_extraction_mode: chunks`, observations and consolidation off), so no LLM runs
  on the server, and nothing is injected. Differences from the raw log: no SQL tools (`log_query`, `log_describe`,
  `sessions_query`), DolphinBench gets `log_read` for whole messages, and search takes plain words (no FTS operators).
- `prompt-mirror.txt`, `clb-prompt-mirror.txt`: Hatchery's prompts with only the memory sentences swapped for Hindsight
- `hermes-plugin-source-text.diff`: the Hindsight Hermes plugin change used on DolphinBench (`recall_chunk_tokens`:
  recall also returns the source conversation)
- `cost_account.py`: agent + memory cost per run (`--price haiku|luna`); `turn_latency.py`: time from question to reply
  from Hermes' agent.log in each result

Fair-harness settings for both memories: tool search off (`AMB_TOOL_SEARCH=off`, `CLB_TOOL_SEARCH=off`), only the task
tools and the setup's own memory tools (`AMB_TOOLSETS=dolphinbench-apps,memory` for Hindsight; the raw log is forced
to `dolphinbench-apps,log`).
CL Bench parity also needs `CLB_HS_PROMPT=clb-prompt-mirror.txt` and `CLB_MEMORY_STATUS=1` (without them the raw
log alone gets Hatchery's search-first prompt and the memory-status line). Each result now saves these settings
(`settings` in CL Bench results; `toolsets`, `tool_search`, `prompt_suffix` in DolphinBench results); results from
before this change do not.

Costs: `cost_account.py` bills every call at the base rate and prints an upper bound for Haiku's >100K-prompt rate;
per-call figures come from `reprice_haiku_tiers.py` over each run's logged calls.

## Run the study setups

All runs use Hermes with Claude Haiku 5.5 on the Claude subscription (`CLAUDE_CODE_OAUTH_TOKEN`), and the
Hindsight setups a Hindsight server (`HINDSIGHT_HTTP_URL`, `HINDSIGHT_HTTP_KEY`). Paths are from the repo root.

**DolphinBench**: one command per setup (Hindsight 4,096 / 1,024 / 8,192 recall tokens, raw log), plus how to
build the bank, the raw-log store and the source-text plugin per persona, are in
[`dolphinbench/README.md`](../../dolphinbench/README.md#run-the-memory-studys-set-ups). `--split` is the persona
(morgan, alex, riley); `--memory hermes-hybrid` runs `isolated.py --setup hindsight-hybrid`,
`--memory hermes-rawlog-log` runs `--setup rawlog-log`, and each test is graded by `judge_haiku.py`.

**CL-Bench** (`database_exploration`, schedule `default`; Hermes runs on the host: `hermes` on PATH or
`HERMES_BIN`). The plugin is copied once into a cached template home, so each plugin gets its own
`CLB_HERMES_TEMPLATE`. The source-text plugin is built as in `dolphinbench/README.md`.

```bash
CLB=(CLB_HERMES_MODEL=claude-haiku-5-5 CLB_HERMES_REASONING=medium CLB_TOOL_SEARCH=off CLB_RUNS=5)
HS=(CLB_HS_PROMPT="$(cat studies/hindsight-vs-rawlog/clb-prompt-mirror.txt)" CLB_MEMORY_STATUS=1)
RUN=(uv run amb run --dataset clbench --split database_exploration --category default)

# raw log
env "${CLB[@]}" CLB_LOG_MCP=$PWD/dolphinbench/harness/log_mcp.py \
  "${RUN[@]}" --memory hermes-rawlog-log --name raw-log
# raw log on Hindsight sessions (HINDSIGHT_HTTP_URL / HINDSIGHT_HTTP_KEY: a new bank per rollout)
env "${CLB[@]}" "${RUN[@]}" --memory hermes-rawlog-hs --name raw-log-hindsight-sessions
# Hindsight as shipped (the plugin as a user installs it: CLB_HERMES_PLUGIN_DIR, default ~/.hermes/plugins/hindsight)
env "${CLB[@]}" "${HS[@]}" \
  "${RUN[@]}" --memory hermes-hybrid --name hindsight
# Hindsight with source text
env "${CLB[@]}" "${HS[@]}" CLB_HERMES_PLUGIN_DIR=$HOME/.cache/amb/hindsight-plugin-source-text \
  CLB_HERMES_TEMPLATE=$HOME/.cache/amb/hermes-template-source-text \
  CLB_HS_EXTRA='{"recall_types": ["world", "experience", "observation"], "recall_chunk_tokens": 4000}' \
  "${RUN[@]}" --memory hermes-hybrid --name hindsight-source-text
# Hindsight as shipped, recall capped at 1,024 tokens
env "${CLB[@]}" CLB_RUNS=3 "${HS[@]}" CLB_HS_EXTRA='{"recall_max_tokens": 1024}' \
  "${RUN[@]}" --memory hermes-hybrid --name hindsight-recall-1k
```

**TriageBench** (data: `git submodule update --init datasets`; Hermes on the host via `HERMES_BIN`, e.g.
`~/.cache/amb/dolphinbench-hermes/.venv/bin/hermes`; the Hindsight plugin from `TRIAGE_PLUGIN_DIR`, default
`~/.hermes/plugins/hindsight`). Model and effort are the mode's defaults (`claude-haiku-5-5`, `high`).

```bash
uv run amb run --dataset triagebench --split hidden-500 --memory hermes-rawlog --name raw-log
uv run amb run --dataset triagebench --split hidden-500 --memory hermes-hindsight --name hindsight
uv run amb run --dataset triagebench --split hidden-500 --memory hermes-rawlog-hs --name raw-log-hindsight-sessions
TRIAGE_BANK_WAIT=background \
  uv run amb run --dataset triagebench --split hidden-1000 --memory hermes-hindsight --name hindsight-back-to-back
uv run amb run --dataset triagebench --split hidden-1000 --memory hermes-hindsight-recall2k --name hindsight-recall-2k-back-to-back
```

An interrupted Hindsight stream resumes in its bank: `TRIAGE_BANK=<bank> TRIAGE_SKIP_TICKETS=<tickets done>` with the
same command (the bank name is in the result's `trg_bank`).

## TriageBench (background agents), merged from `feat/triagebench`

- Runner and arms: `src/memory_bench/modes/triage.py`; dataset: `src/memory_bench/dataset/triagebench.py`
  (data in the `datasets` submodule); report: `scripts/triage_report.py`;
  `triage/grade_trace.py` grades a trace's state.db, `triage/clockcheck.py` counts tickets run on the wrong day.
- The raw-log arm here is Hatchery's prompt with Hermes's built-in `session_search`, not Hatchery's `sessions.ts` tools.
- `hermes-hindsight-tuned` uses retain and observations missions written for this help desk: a labelled variant,
  not a fair arm. `hermes-hindsight-lookup` changes the plugin's recall note to ask for lookups (mildly tailored).
- Known gaps: the agent cost in `triage.py` prices every call at Haiku's <=100K-prompt rate; re-price from agent.log
  with `reprice_haiku_tiers.py`. Hindsight's server cost is not in `trg_cost_usd`.
