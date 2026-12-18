from .base import MemoryProvider
from .bm25 import BM25MemoryProvider
from .claude_note import ClaudeNoteMemoryProvider
from .cognee import CogneeMemoryProvider
from .hindsight import HindsightCloudMemoryProvider, HindsightHTTPMemoryProvider, HindsightMemoryProvider
from .hindsight_knowledge import HindsightKnowledgeMemoryProvider
from .hindsight_support import HindsightSupportKnowledgeProvider, HindsightSupportLinkedProvider, HindsightSupportMemoryProvider
from .mastra import MastraMemoryProvider
from .mastra_om import MastraOMMemoryProvider
from .mem0 import Mem0MemoryProvider
from .mem0_cloud import Mem0CloudMemoryProvider
from .hybrid_search import HybridSearchMemoryProvider
from .ogham import OghamMemoryProvider
from .supermemory import SupermemoryMemoryProvider
from .none import NoMemoryProvider
from .hscoding import HsCodingProvider
from .claude_memory import (ClaudeStockHindsightProvider, ClaudeStockProvider, HermesHindsightProvider,
                            HermesHindsightLookupProvider, HermesHindsightRecall2kProvider,
                            HermesHindsightSyncRetainProvider, HermesHindsightTunedProvider, HermesHybridProvider,
                            HermesInjectProvider, HermesDefaultProvider, HermesNoneProvider,
                            HermesRawlogHsProvider, HermesRawlogLogProvider, HermesRawlogProvider)

REGISTRY: dict[str, type[MemoryProvider]] = {
    "vanilla": NoMemoryProvider,
    "hindsight-coding": HsCodingProvider,
    "claude-stock": ClaudeStockProvider,
    "claude-stock-hindsight": ClaudeStockHindsightProvider,
    "hermes-hindsight": HermesHindsightProvider,
    "hermes-none": HermesNoneProvider,
    "hermes-rawlog": HermesRawlogProvider,
    "hermes-rawlog-log": HermesRawlogLogProvider,
    "hermes-rawlog-hs": HermesRawlogHsProvider,
    "hermes-default": HermesDefaultProvider,
    "hermes-inject": HermesInjectProvider,
    "hermes-hybrid": HermesHybridProvider,
    "hermes-hindsight-tuned": HermesHindsightTunedProvider,
    "hermes-hindsight-lookup": HermesHindsightLookupProvider,
    "hermes-hindsight-syncretain": HermesHindsightSyncRetainProvider,
    "hermes-hindsight-recall2k": HermesHindsightRecall2kProvider,
    "bm25": BM25MemoryProvider,
    "claude-note": ClaudeNoteMemoryProvider,
    "cognee": CogneeMemoryProvider,
    "hindsight": HindsightMemoryProvider,
    "hindsight-cloud": HindsightCloudMemoryProvider,
    "hindsight-http": HindsightHTTPMemoryProvider,
    "hindsight-knowledge": HindsightKnowledgeMemoryProvider,
    "hindsight-support-memory": HindsightSupportMemoryProvider,
    "hindsight-support-knowledge": HindsightSupportKnowledgeProvider,
    "hindsight-support-linked": HindsightSupportLinkedProvider,

    "mastra": MastraMemoryProvider,
    "mastra-om": MastraOMMemoryProvider,
    "mem0": Mem0MemoryProvider,
    "mem0-cloud": Mem0CloudMemoryProvider,
    "ogham": OghamMemoryProvider,
    "qdrant": HybridSearchMemoryProvider,
    "supermemory": SupermemoryMemoryProvider,
}
# legacy aliases (docs/scripts used these); canonical names above
REGISTRY["none"] = NoMemoryProvider
REGISTRY["hscoding"] = HsCodingProvider


def get_memory_provider(name: str) -> MemoryProvider:
    if name not in REGISTRY:
        raise ValueError(f"Unknown memory provider: '{name}'. Available: {list(REGISTRY)}")
    return REGISTRY[name]()
