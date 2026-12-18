# DolphinBench in AMB

[DolphinBench](https://github.com/mem0ai/dolphinbench) (mem0ai, Apache-2.0) asks whether an
assistant *acts* on what it remembers. A persona's chat history (3,400+ messages over three
years) goes into memory; then each of 200 tests per persona is one fresh request that only goes
right with a remembered fact, done through simulated apps (email, CRM, calendar, Discord...).
The test is graded on the app calls: exact checks, plus an LLM judge where a paraphrase should pass.

DolphinBench owns the history, tests, apps and graders. AMB adds only:

- `UPSTREAM` — the commit of [our fork](https://github.com/nicoloboschi/dolphinbench/tree/hindsight-rerun),
  which adds two tools: a loader that puts a persona's history into a Hindsight bank, and a
  test driver that runs Hermes without the release's Docker image
- `harness/run.py` — keeps that checkout and a Hermes checkout at their pins, loads a persona, or
  runs one test and prints its verdict (the `hermes-hindsight` arm)
- `harness/isolated.py` — runs one test in a fresh Hermes container (`agents/hermes`) under one memory
  set-up; `harness/judge_haiku.py` grades its judge checks with DolphinBench's judge prompts on Claude Haiku
- the `dolphinbench` dataset and mode, and its arms

## Run: the memory study's set-ups

The study (`studies/hindsight-vs-rawlog/`) runs Hermes with Claude Haiku 5.5 (`claude-haiku-5-5`) on the
Claude subscription, one fresh container per test, and grades the judge checks with Haiku
(`judge_haiku.py`, its `passed_proxy` is the verdict). Both the agent and the judge use
`CLAUDE_CODE_OAUTH_TOKEN` (`claude setup-token`).

| `--memory` | set-up (`isolated.py --setup`) | memory |
|---|---|---|
| `hermes-hybrid` | `hindsight-hybrid` | Hindsight plugin 2.0.0: recall on the message injected, plus its tools |
| `hermes-rawlog-log` | `rawlog-log` | Hatchery's raw log: the persona's messages in a SQLite log, read with its `log_*` tools (`harness/log_mcp.py`) |
| `hermes-rawlog-hs` | `rawlog-hs` | the same log in a Hindsight session (bank `amb-hslog-<persona>`, `retain_extraction_mode: chunks`, no observations, no consolidation: no LLM), read with `log_search` (Hindsight's session search) and `log_read` (`harness/hs_sessions_mcp.py --kind log`); no SQL tools |

(`hermes-inject`, `hermes-rawlog`, `hermes-default`, `hermes-none` map to the other set-ups in `isolated.py`.)

Once:

```bash
docker build -t amb-hermes agents/hermes          # the agent's image (AMB_HERMES_IMAGE)
uv run python -c "import sys; sys.path.insert(0, 'dolphinbench/harness'); import run; run.ensure()"   # the fork + Hermes at their pins
export CLAUDE_CODE_OAUTH_TOKEN=...
FORK=~/.cache/amb/dolphinbench                     # the pinned fork (DOLPHINBENCH_CHECKOUT)
```

Per persona (morgan, alex, riley), build the memory the set-up reads:

```bash
# Hindsight: the persona's history into a bank, each message stamped with its story date (then wait
# for the bank's consolidation to finish)
export HINDSIGHT_HTTP_URL=https://... HINDSIGHT_HTTP_KEY=...
uv run python dolphinbench/harness/load_ts.py --persona morgan --bank memstudy-dolphin-morgan \
    --usage-out load-morgan-usage.jsonl
# raw log: the persona's user messages in one SQLite log, where isolated.py looks for it
# (AMB_DOLPHIN_STORES, default ~/.cache/amb/memstudy/log-<persona>.db)
mkdir -p ~/.cache/amb/memstudy
uv run python dolphinbench/harness/log_mcp.py build \
    --life-sim $FORK/registry/personas/morgan/life_sim.yaml --db ~/.cache/amb/memstudy/log-morgan.db
```

The Hindsight set-up also uses the study's prompt and a plugin whose recall returns the source
conversation (`recall_chunk_tokens`). Build that plugin once (one hunk, the read-only guard, is
rejected: the fork's copy already has it):

```bash
cp -r $FORK/tools/hindsight-plugin-2.0.0 ~/.cache/amb/hindsight-plugin-source-text
patch -d ~/.cache/amb/hindsight-plugin-source-text -p3 < studies/hindsight-vs-rawlog/hermes-plugin-source-text.diff
```

Then one command per set-up (`--split` is the persona):

```bash
HS_ENV=(AMB_TOOL_SEARCH=off AMB_TOOLSETS=dolphinbench-apps,memory DOLPHINBENCH_BANK=memstudy-dolphin-morgan
        AMB_HS_PROMPT="$(cat studies/hindsight-vs-rawlog/prompt-mirror.txt)"
        AMB_HS_PLUGIN_DIR=$HOME/.cache/amb/hindsight-plugin-source-text)

# Hindsight, recall budget 4,096 tokens (the plugin's default)
env "${HS_ENV[@]}" AMB_HS_EXTRA='{"recall_types": ["world", "experience", "observation"], "recall_chunk_tokens": 4000}' \
  uv run amb run --dataset dolphinbench --split morgan --memory hermes-hybrid --name hindsight

# Hindsight, recall budget 1,024 tokens
env "${HS_ENV[@]}" AMB_HS_EXTRA='{"recall_types": ["world", "experience", "observation"], "recall_chunk_tokens": 4000, "recall_max_tokens": 1024}' \
  uv run amb run --dataset dolphinbench --split morgan --memory hermes-hybrid --name hindsight-recall-1k

# Hindsight, recall budget 8,192 tokens
env "${HS_ENV[@]}" AMB_HS_EXTRA='{"recall_types": ["world", "experience", "observation"], "recall_chunk_tokens": 4000, "recall_max_tokens": 8192}' \
  uv run amb run --dataset dolphinbench --split morgan --memory hermes-hybrid --name hindsight-recall-8k

# raw log (its toolsets are fixed: the apps and the log)
AMB_TOOL_SEARCH=off uv run amb run --dataset dolphinbench --split morgan --memory hermes-rawlog-log \
  --name raw-log

# raw log on Hindsight sessions: load the log into one session per persona (bank amb-hslog-<persona>, no LLM), then run
HS_URL=$HINDSIGHT_HTTP_URL HS_KEY=$HINDSIGHT_HTTP_KEY uv run python dolphinbench/harness/hs_sessions_mcp.py \
  seed-dolphin --life-sim $FORK/registry/personas/morgan/life_sim.yaml --bank amb-hslog-morgan
AMB_TOOL_SEARCH=off uv run amb run --dataset dolphinbench --split morgan --memory hermes-rawlog-hs \
  --name raw-log-hindsight-sessions
```

Each test's container can run as a pod instead of on the local Docker: `AMB_HERMES_BACKEND=kubernetes`,
`AMB_HERMES_K8S_CONTEXT`, `AMB_HERMES_K8S_NAMESPACE` (default `amb`), `AMB_HERMES_IMAGE` (the image above, pushed
where the cluster pulls from), and optionally `AMB_HERMES_K8S_NODE_SELECTOR` (JSON). The published
`raw-log-hindsight-sessions` runs did so; a loaded laptop makes Hermes' gateway miss its start deadline.

`DOLPHINBENCH_MODEL` sets the agent model (default `claude-haiku-5-5`). Each row keeps the app calls,
the judge's verdict (`db_passed_proxy`) and the settings the test ran with.

## Run: `hermes-hindsight` (the published runs' agent)

```bash
export HINDSIGHT_HTTP_URL=https://... HINDSIGHT_HTTP_KEY=...
# 1. load the persona's history (once per bank; ~3,400 saves), then wait for consolidation
uv run python dolphinbench/harness/run.py load --persona morgan --bank dolphinbench-morgan
# 2. run the 200 tests
DOLPHINBENCH_BANK=dolphinbench-morgan DOLPHINBENCH_MODEL=gpt-5.6-luna \
  uv run amb run --dataset dolphinbench --split morgan --memory hermes-hindsight
```

This arm runs Hermes on the host through the fork's driver, on the Codex subscription: the driver copies
the `openai-codex` login from `~/.hermes/auth.json` into a throwaway Hermes home (`hermes auth add
openai-codex` first). Its judge checks are not graded here (see Status).

### How `hermes-hindsight` differs from the published runs

The published runs are Hermes + GPT 5.6 Luna (high reasoning), judge `gpt-5.6-sol`. This arm keeps the
agent, model, tests, apps and graders, and changes only what made the published Hindsight run not the
product a user installs:

| | Published Hindsight run (Aug 2026) | This arm |
|---|---|---|
| Plugin | Hermes's bundled Hindsight plugin, client 0.6.1 | Hindsight Hermes plugin **2.0.0**, installed as a user installs it |
| Automatic recall | Injected the *previous* turn's recall, so a one-message test got nothing unless the agent searched itself | Recalls for the current message on a session's first turn (2.0.0 default) |
| Server | Self-hosted 0.9.2, patched (forced tool choice, sequence fixes) | Hindsight server as deployed, unpatched |
| Hermes | Commit `935c1e89` (0.21.0) + DolphinBench's patch | Commit `fa4ed19d` (2.0.0 needs Hermes >= 0.21.4); no patch |
| Writes during tests | Off (DolphinBench patch) | Off: one guarded line in our copy of the plugin, same effect |
| Loading history | Hermes replays each message; the plugin saves the turn | The **same turns**, sent in the plugin's format: each user message with the reply Luna gave in the published Hindsight run (skips 3,400 paid agent calls) |
| "Today" | The run date, which was before every test's date | The test's date (`tools/storyclock`): run later, the real date makes dates in a request look past |

## Status

The study's set-ups are fully graded (exact checks, then the Haiku judge). For `hermes-hindsight`,
exact checks are graded locally; 187 of Morgan's 200 tests also have judge checks; until those
are graded with `gpt-5.6-sol`, such a test counts as not passed (`judge_reason: needs judge`), so
an accuracy here is a lower bound. Each row keeps the app calls, so grading needs no rerun.
