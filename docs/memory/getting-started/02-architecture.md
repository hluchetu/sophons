# 2. Architecture

Sophons coordinates memory behavior through dependencies supplied by the application.

```mermaid
flowchart TD
    App[Application] --> Agent[Sophons Agent]
    Agent --> Sessions[SessionManager]
    Agent --> Context[ConversationManager]
    Agent --> Memory[MemoryManager]
    Sessions --> SessionImpl[Your session persistence]
    Memory --> Extractor[MemoryExtractor]
    Memory --> Store[MemoryStore]
    Store --> Storage[Your MemoryStorage]
    Store --> Retriever[Your MemoryRetriever]
```

## Session memory

The application supplies a `SessionManager` and a stable session ID. The manager
loads earlier messages and saves the updated conversation. This preserves
continuity when the agent is invoked again for that session.

Session messages and selected model context are different: the context manager
can trim what the model sees while the stored transcript remains complete.

## Long-term memory

The application supplies a `MemoryStore` configured with storage and, optionally,
retrievers. `MemoryManager` uses that store to retrieve relevant entries and
persist information returned by the extractor.

```python
from sophons.memory import MemoryManager, MemoryStore, MemoryStoreConfig

store = MemoryStore(
    storage=my_storage,
    retrievers=[my_retriever],
)
memory = MemoryManager(
    stores=[MemoryStoreConfig(
        name="main",
        description="Application memory",
        store=store,
    )],
    extractor=my_extractor,
    namespace=my_namespace,
)
```

The `my_*` values are application-supplied instances and an authorized namespace.
This illustrates composition; the complete local example is in the walkthrough.

## Dependency boundaries

| Sophons coordinates | The application supplies |
|---|---|
| Session load/save calls | Session persistence implementation |
| Working-context selection | Context strategy and budget |
| Extraction and memory lookup | Extractor, storage and retrieval implementations |
| Namespace-policy checks | Authenticated identity and current access rules |
| Entry conflict handling | Policies for accepting, correcting and retaining information |

A storage dependency handles entry persistence. A retriever handles relevance.
They may share a backend or use different systems. A storage implementation alone
is not a semantic-search implementation.

The current `MemoryStore` can invalidate conflicting entries by key or subject.
Applications requiring richer consolidation supply additional policy around that
operation; the SDK does not verify the truth of extracted statements.

## The memory cycle

1. Load messages for the current session.
2. Retrieve relevant memories in the authorized namespace.
3. Prepare model context and execute the agent.
4. Save the session through the supplied session manager.
5. Extract and store durable information when the application permits learning.

The high-level `Agent` can coordinate these operations. Applications using
`AgentLoop` directly coordinate persistence and memory calls around their own
accepted-result lifecycle.

**Next:** [Choose your integration path](03-choosing-how-to-use-memory.md).
