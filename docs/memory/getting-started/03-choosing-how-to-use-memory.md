# 3. Choosing how to use memory

Choose how your application calls Sophons memory. The session and memory operations
stay the same; the integration path determines who invokes them and when.

## Integration paths

| Path | Who invokes memory | Use it when |
|---|---|---|
| Direct Python calls | Your application | You want to inspect the operations or control their timing |
| Agent integration | Sophons `Agent` | You want session persistence and configured memory behavior coordinated with agent runs |
| Custom hooks | Your application at selected lifecycle events | You need conditional recall or context preparation |
| Memory tools | The model requests an operation | You want optional, query-dependent remembering or recall |

These paths compose. For example, configure automatic session persistence and
recall while also exposing a search-memory tool.

## Start with direct calls

Use this path for the first walkthrough. It makes each operation visible:

```python
from sophons.models.messages import Message

await sessions.save(
    "session-1",
    [Message(role="user", content="I prefer brief answers with examples.")],
)

history = await sessions.load("session-1")
await memory.add(messages=history, namespace=namespace)
entries = await memory.search(
    query="answer style", namespace=namespace, limit=5,
)
```

`sessions`, `memory` and `namespace` are configured dependencies. The next chapter
provides a complete runnable example. Use the same session dependency to resume a
conversation and the same memory namespace to recall information across sessions.

## Let the agent coordinate memory

When you are ready to connect those operations to an agent:

```python
from sophons.agents import Agent

agent = Agent(
    model=model,
    session_manager=sessions,
    memory_manager=memory,
)
result = await agent.run("Help me understand this topic", session_id="session-1")
```

The session manager supplies conversation history. The memory manager's configuration
controls namespace selection, recall and automatic extraction. Configure an extractor
for `add()` to learn from messages; without one it returns a skipped result.

Use this path when the agent's lifecycle fits your application. If your application
accepts and persists results separately, coordinate extraction at that boundary.

## Use hooks for selected lifecycle behavior

Hooks let you observe messages or attach prepared memory context before a model
call. They are useful when your application needs its own recall query, eligibility
rules or context composition. Current hook callbacks are synchronous, so prepare
network-backed context beforehand.

The agent-integration chapter covers the hook events and the difference between
agent completion and application acceptance.

## Expose memory tools when the model should choose

Sophons includes `SearchMemoryTool` and `AddMemoryTool`. Both receive a configured
manager and an application-bound namespace. The model supplies a query or memory
content; your integration determines which scope it may access.

Tools are useful for occasional recall and explicit remembering. They do not
replace session persistence or guarantee extraction after every interaction.

## Supply dependencies once

Every path uses the same configured session and memory components. Supply your
storage to `MemoryStore`, and supply that store and an extractor to `MemoryManager`.
Users can begin with available implementations and later replace dependencies.
Implementing a storage backend is an extension task, not a prerequisite for the
first walkthrough. `sophons.memory.MemoryConfig` can provide the shared actor,
session and namespace configuration for
the agent integration shown above.

**Next:** [Save a session, extract a preference and recall it](04-first-walkthrough.md).
