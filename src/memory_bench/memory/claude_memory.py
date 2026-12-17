"""Claude Code's own memory, as an AMB arm. Agent-side: the memory is files the agent
writes in its container (or the conversation it keeps), so there is nothing to ingest or
retrieve here — the mode that runs the agent picks the arm by provider name. Used by the
`clbench` mode (see `modes/clbench.py`)."""
from .base import MemoryProvider
from ..models import Document


class _AgentSideMemory(MemoryProvider):
    kind = "local"
    provider = "claude-code"
    link = "https://code.claude.com/docs/en/memory"
    concurrency = 3

    def ingest(self, documents: list[Document]) -> None:
        pass

    def retrieve(self, query: str, k: int = 10, user_id: str | None = None,
                 query_timestamp: str | None = None) -> tuple[list[Document], dict | None]:
        return [], None


class ClaudeStockProvider(_AgentSideMemory):
    name = "claude-stock"
    variant = "stock"
    description = "Claude Code as shipped: auto memory on, told each result, nothing added to the prompt."


class ClaudeStockHindsightProvider(_AgentSideMemory):
    name = "claude-stock-hindsight"
    variant = "stock+hindsight-plugin"
    description = "claude-stock plus the Hindsight coding-agents plugin, installed as a user installs it."

class HermesHindsightProvider(_AgentSideMemory):
    name = "hermes-hindsight"
    provider = "hermes"
    link = "https://hindsight.ai/sdks/integrations/hermes"
    variant = "stock-plugin"
    description = "Hermes with the Hindsight plugin, installed and configured as a user does (dolphinbench)."


# Hermes' memory set-ups for CL-Bench (`clbench/systems/_amb/hermes.py`), DolphinBench (`modes/dolphinbench.py`)
# and the triage mode (`modes/triage.py`); each mode picks its arm by these names.
class _HermesCLB(_AgentSideMemory):
    provider = "hermes"
    link = "https://github.com/NousResearch/hermes-agent"


class HermesNoneProvider(_HermesCLB):
    name = "hermes-none"
    variant = "none"
    description = "Hermes, nothing carried over: a fresh home for every question or event."


class HermesRawlogProvider(_HermesCLB):
    name = "hermes-rawlog"
    variant = "session_search"
    description = "Hermes keeps its session store and searches it (session_search), told to by the raw-log prompt."


class HermesRawlogLogProvider(_HermesCLB):
    name = "hermes-rawlog-log"
    variant = "hatchery-sessions-log"
    description = ("Hatchery's raw log: the past verbatim, read with its tools (CL-Bench: sessions_list/search/read/query, "
                   "DolphinBench: log_describe/search/query).")


class HermesRawlogHsProvider(_HermesCLB):
    name = "hermes-rawlog-hs"
    variant = "raw-log-on-hindsight-sessions"
    description = ("The raw log with Hindsight as its store: the past appended to Hindsight sessions (chunks retain, "
                   "no LLM, no observations) and read with Hindsight's session search instead of local SQLite; "
                   "nothing injected. dolphinbench/harness/hs_sessions_mcp.py.")


class HermesDefaultProvider(_HermesCLB):
    name = "hermes-default"
    variant = "builtin-memory+session_search"
    description = "Hermes as shipped: built-in memory (MEMORY.md / USER.md) and session_search, kept across questions."


class HermesInjectProvider(_HermesCLB):
    name = "hermes-inject"
    variant = "hindsight-plugin:context"
    description = "Hindsight plugin: auto-retain, recall on the current message injected, no memory tools."


class HermesHybridProvider(_HermesCLB):
    name = "hermes-hybrid"
    variant = "hindsight-plugin:hybrid"
    description = "Hindsight plugin: auto-retain, recall on the current message injected, and its tools."


class HermesHindsightTunedProvider(_HermesCLB):
    name = "hermes-hindsight-tuned"
    variant = "stock-plugin+missions"
    description = "Triage: hermes-hindsight with the bank's retain and observations missions set for a help desk."


class HermesHindsightLookupProvider(_HermesCLB):
    name = "hermes-hindsight-lookup"
    variant = "stock-plugin+lookup-preamble"
    description = "Triage: hermes-hindsight whose note over recalled memories asks the agent to look up the customer and later updates."


class HermesHindsightSyncRetainProvider(_HermesCLB):
    name = "hermes-hindsight-syncretain"
    variant = "stock-plugin+sync-retain"
    description = "Triage: hermes-hindsight that stores each conversation before moving on (retain_async off)."


class HermesHindsightRecall2kProvider(_HermesCLB):
    name = "hermes-hindsight-recall2k"
    variant = "stock-plugin+recall-2048"
    description = "Triage: hermes-hindsight with half the recalled memory per message (recall_max_tokens 2048)."
