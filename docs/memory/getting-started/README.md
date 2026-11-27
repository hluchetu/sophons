# Getting started with Sophons Memory

Use Sophons memory to resume conversations and recall useful information across
sessions. Supply your application's session persistence, memory storage,
retrieval and extraction dependencies through Sophons' interfaces.

## Install Sophons

```bash
pip install sophons
```

Memory is part of the main `sophons` distribution. `MemoryConfig` supplies the
actor, session and namespace template shared by the session and memory managers.

## Start here

| Order | File | What you learn |
|---|---|---|
| 1 | [Memory concepts](01-memory-concepts.md) | Sessions, working context, extracted memories and namespaces |
| 2 | [Architecture](02-architecture.md) | How the components fit together through dependency injection |
| 3 | [Choosing how to use memory](03-choosing-how-to-use-memory.md) | Choose direct calls, agent integration, hooks or tools |
| 4 | [Your first memory example](04-first-walkthrough.md) | Save a session, extract a preference, reopen storage and recall it |
| 5 | [Control what the agent remembers](05-agent-integration-and-hooks.md) | Configure recall, extraction, tools and hooks |
| 6 | [Application lifecycle](06-production-lifecycle.md) | Bind scopes, accept interactions, correct memories and forget information |

## Components

| Component | Responsibility |
|---|---|
| `SessionManager` | Load and save messages for a session |
| `ConversationManager` | Prepare messages within the model's context budget |
| `MemoryManager` | Coordinate long-term extraction and retrieval |
| `MemoryStore` | Coordinate storage, conflict handling and retrieval |
| `MemoryStorage` | Store and fetch memory entries using your implementation |
| `MemoryRetriever` | Rank relevant entries using your implementation |
| `MemoryExtractor` | Identify durable information from messages |

For example, provide your storage when creating a store:

```python
from sophons.memory import MemoryStore

store = MemoryStore(storage=my_storage)
```

`my_storage` implements `MemoryStorage`. The application chooses how and where
it persists entries. Session persistence and retrieval are supplied independently.

The walkthrough uses local development implementations to make these interfaces
visible. Applications can replace them without changing the memory operations.

## Compose both memory layers

```python
from sophons.agents import Agent
from sophons.memory import MemoryConfig, MemoryManager, MemoryStore, MemoryStoreConfig
from sophons.memory import StorageSessionManager

config = MemoryConfig(
    actor_id="user-42",
    session_id="chat-42",
    namespace="/preferences/{actorId}/",
)
sessions = StorageSessionManager(config=config, storage=my_session_storage)
store = MemoryStore(
    storage=my_memory_storage,
    retrievers=[my_retriever],
    namespace_policy=config,
)
memory = MemoryManager(
    config=config,
    stores=[MemoryStoreConfig(name="main", description="User preferences", store=store)],
    extractor=my_extractor,
)
agent = Agent(model=my_model, session_manager=sessions, memory_manager=memory)
result = await agent.run("Help me", session_id=config.session_id)
```

Supply configured `my_*` dependencies. An existing session manager can be passed
as `session_manager=` instead of `session_storage=`. The package does not create
or close your storage resources.

Run the memory example:

```bash
python docs/memory/getting-started/quickstart.py
```
