# CL-Bench in AMB

[Continual Learning Bench](https://github.com/pgasawa/continual-learning-bench)
([paper](https://arxiv.org/abs/2606.05661)) asks whether an agent gets better at a task by
remembering it: it works through a sequence of instances in one environment, is told how
each went, and is scored on all of them. Memory is built *during* the run, so there is
nothing to ingest beforehand and no answer to judge — CL-Bench's environment scores it.

CL-Bench owns the tasks, environments and scoring. AMB adds only:

- `systems/` — the arms, as CL-Bench systems (all CL-Bench's Claude Code agent, CLI in Docker)
- `schedules/` — extra schedules (`multi_group_30`, `multi_group_15`, `smoke_3` for a 3-question check)
- `harness/run.py` — keeps a checkout at the commit in `UPSTREAM`, links the two above into
  it, runs one rollout and reduces its trace to a summary

## Run

```bash
export CLAUDE_CODE_OAUTH_TOKEN=...      # `claude setup-token` — runs on a Claude subscription
                                        # (or ANTHROPIC_API_KEY)
uv run amb run --dataset clbench --split database_exploration --category multi_group_15 \
    --mode clbench --memory vanilla              # and claude-stock, claude-stock-hindsight
```

Needs Docker. The first run clones CL-Bench into `~/.cache/amb/clbench` (`CLBENCH_CHECKOUT`
overrides) and downloads the task's databases (~800 MB). `CLB_RUNS` (default 3) sets the
rollouts per schedule; `CLB_MODEL` the agent model (default `claude-sonnet-4-6`);
`CLB_CLAUDE_VERSION` the Claude Code release (default 2.1.335).

## Arms

| `--memory` | CL-Bench system | what carries over between questions |
|---|---|---|
| `vanilla` | `amb_stateless` | nothing: all Claude wrote is wiped (the baseline) |
| `claude-stock` | `amb_claude_stock` | Claude Code as it ships: its built-in auto memory |
| `claude-stock-hindsight` | `amb_claude_stock_hindsight` | the same plus the Hindsight plugin, installed as a user installs it (`HINDSIGHT_HTTP_URL`) |

Every arm runs the same agent, model and effort, starts each question in a fresh session,
and is told each result in one line, as a user would ("That question is over. Result: ...").
None adds a prompt about memory: what to keep is left to Claude Code and the plugin, as
shipped. Rollout *i* answers the same questions in the same order in every arm, so arms
compare question by question. Gain is an arm's score minus `vanilla`'s.

### Hermes arms

The same task driven by the Hermes agent (`systems/_amb/hermes.py`), headless (`hermes -z`) on
the host in a throwaway home, to compare five memory set-ups. Like the Claude arms the agent
only answers CL-Bench's QUERY/ANSWER JSON (CL-Bench runs the SQL); it gets no task tools.

| `--memory` | CL-Bench system | what carries over between questions |
|---|---|---|
| `hermes-none` | `amb_hermes_none` | nothing: a fresh Hermes home per question |
| `hermes-rawlog` | `amb_hermes_rawlog` | the session store; `session_search` on, and told to search it (Hatchery's raw-log prompt as `agent.system_prompt`, `RAWLOG_PROMPT`) |
| `hermes-rawlog-hs` | `amb_hermes_rawlog_hs` | `hermes-rawlog-log` with Hindsight as the store: each finished question appended to a Hindsight session (bank `retain_extraction_mode: chunks`, no observations, no consolidation: no LLM), and `sessions_list`/`sessions_search`/`sessions_read` answered by Hindsight's session search (`dolphinbench/harness/hs_sessions_mcp.py --kind sessions`; no `sessions_query`) |
| `hermes-default` | `amb_hermes_default` | Hermes as shipped: built-in memory (`MEMORY.md`/`USER.md`) and `session_search`, no instruction |
| `hermes-inject` | `amb_hermes_inject` | Hindsight plugin: auto-retain, recall on the current message injected (`recall_sync`), no tools (`memory_mode: context`) |
| `hermes-hybrid` | `amb_hermes_hybrid` | Hindsight plugin: the same plus its tools (`memory_mode: hybrid`) |

```bash
source ~/.config/amb-memstudy/env      # HINDSIGHT_HTTP_URL / HINDSIGHT_HTTP_KEY for the Hindsight arms
CLB_RUNS=1 OMB_ANSWER_LLM=gemini uv run amb run --dataset clbench --split database_exploration \
    --category smoke_3 --mode clbench --memory hermes-none
```

`CLB_HERMES_MODEL` picks the model: `gpt-6-luna` (default; the Codex subscription login in
`~/.codex`) or `claude-haiku-5-5` (`CLAUDE_CODE_OAUTH_TOKEN`); `CLB_HERMES_REASONING` the effort
(default `high`). Each question row in the result (`clb_instances`) carries its seconds, tokens,
$ (priced from models.dev, see `PRICES`) and memory tool calls; the Hindsight arms also carry the
bank after the question, and the rollout the bank's write cost when the server logs LLM requests.

## How learning carries over

A rollout is one ordered run of questions; whatever the arm kept from questions 1..n is
there for question n+1. A question answered wrong, over budget or timed out scores 0 but
still ends with the right answer and its SQL in the feedback, so the chain never breaks.
Rollouts are independent: each starts with empty memory, so running fewer of them
(`CLB_RUNS`, `--query-limit`) changes nothing else. A shorter rollout must be a prefix of
the order (`multi_group_15` is the first 15 of `multi_group_30`), never a sample.

## Schedules (`--category`)

- `multi_group_30` — 30 questions, original database. The article's chart is a running mean
  over 30 questions; it does not name its schedule.
- `multi_group_15` — the first 15 of those (a cheaper run).
- `default` — CL-Bench's own: 20 questions, a schema migration, 20 more.
