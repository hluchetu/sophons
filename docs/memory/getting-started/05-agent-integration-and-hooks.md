# 5. Control what the agent remembers

Attach the managers from the walkthrough to an agent, then choose how it recalls
and learns. The same configuration works with application-supplied dependencies.

## Attach memory to an agent

```python
from sophons.agents import Agent, SlidingWindowManager

agent = Agent(
    model=my_model,
    session_manager=sessions,
    memory_manager=memory,
    conversation_manager=SlidingWindowManager(max_tokens=8000),
)
result = await agent.run("Explain this topic with an example", session_id="chat-42")
```

Supply a configured model, session manager and memory manager. The session ID
selects this conversation; the memory namespace selects what persists across
conversations. Keep the same actor namespace when starting a new session for that
actor, and derive it from the application's authenticated identity.

The high-level `Agent` loads session messages, prepares recalled context, runs the
model, saves the session and calls extraction when configured. It does not run
extraction as a separate background service.

For database-backed sessions, see [PostgreSQL session persistence](../postgres-sessions.md).
The application supplies a database client as a dependency.

## Configure recall and extraction

```python
from sophons.memory import MemoryManager, MemoryStoreConfig

memory = MemoryManager(
    stores=[MemoryStoreConfig(
        name="main", description="User preferences", store=my_store,
    )],
    extractor=my_extractor,
    namespace=("user", "user-42", "preferences"),
    inject=True,
    inject_limit=5,
    extract_after_run=True,
    add_search_tool=False,
    add_write_tool=False,
)
```

`my_store` is the configured `MemoryStore` containing your storage and retriever.
`my_extractor` implements `MemoryExtractor`; it can be `LLMMemoryExtractor` with a
configured model. Supply this memory manager when constructing the agent.

| Setting | Default | Meaning |
|---|---|---|
| `inject` | `True` | Recall and attach relevant memories before a run |
| `inject_limit` | `5` | Maximum records attached through automatic recall |
| `extract_after_run` | `True` | Call the extractor after agent execution and session saving |
| `add_search_tool` | `False` | Allow model-directed memory search |
| `add_write_tool` | `False` | Allow explicit memory writes through a tool |

Without an extractor, `add()` returns a skipped result. Storage alone does not
select what to remember. Disabling injection does not delete memories; it stops
automatic context attachment. Disabling automatic extraction does not disable an
explicit `add()` or `remember()` call.

If your application validates successful results separately, set
`extract_after_run=False` and invoke extraction at its acceptance boundary. The
current agent calls its configured extraction path after the loop returns and
session saving succeeds; the flag is not an application-success policy.

## Choose when model-based extraction runs

```python
from sophons.memory import IntervalTrigger, LLMMemoryExtractor

extractor = LLMMemoryExtractor(
    model=my_extraction_model,
    trigger=IntervalTrigger(every=3),
)
```

Pass this extractor to `MemoryManager`. The trigger allows an extraction call on
every third invocation of that extractor's gate. It does not collect or persist
messages from skipped invocations. If you want to extract from several interactions
together, your application supplies that batch to `add()`.

Other built-in gates are `AlwaysTrigger` and `MinMessagesTrigger`. The latter
checks the message count in the supplied batch, not the length of the saved session.
You can supply your own trigger implementing `should_extract(messages)`.

## Recall and learn explicitly

```python
from sophons.memory import MemoryEntry
from sophons.models.messages import Message

namespace = ("user", "user-42", "preferences")

# Search existing memories.
entries = await memory.search("answer style", namespace=namespace, limit=5)

# Ask the extractor to select durable information from these messages.
extracted = await memory.add(
    messages=[Message(role="user", content="I prefer brief answers with examples.")],
    namespace=namespace,
)

# Save information that the application has already selected.
await memory.remember(MemoryEntry(
    memory_type="preference",
    namespace=namespace,
    key="answer_style",
    content="Brief answers with examples",
))
```

`add()` and `remember()` are different write paths: extraction versus saving a
prepared entry. Examine the extraction result to see the entries, invalidated keys
or skip reason. Recalled assertions remain contextual information, not verified
source evidence or application policy.

## Let the model use memory tools

Set `add_search_tool=True` or `add_write_tool=True` when constructing the manager.
The agent installs the corresponding tools using its configured static namespace.
The application chooses that scope; the model does not choose another actor.

Automatic recall and tools can be combined. A search tool is useful for an extra
query during execution, but the model may not call it. A write tool saves an explicit
entry and does not require an extractor.

Automatic injection and extraction can use `namespace_resolver` for per-run scope.
The current built-in tools need a configured static `namespace`; they are not
installed for a resolver-only configuration. Construct a scoped manager/agent when
tools are required for different actors.

## Observe memory-enabled runs with hooks

```python
from sophons.agents import Agent, BeforeModelCall, HookRegistry

hooks = HookRegistry()

def before_model(event: BeforeModelCall) -> None:
    print(f"Model input contains {len(event.messages)} messages")

hooks.register(BeforeModelCall, before_model)
agent = Agent(
    model=my_model,
    session_manager=sessions,
    memory_manager=memory,
    hooks=hooks,
)
```

The configured agent already performs automatic recall; this hook observes the
prepared model input. A custom integration can attach separately prepared context.
Callbacks are synchronous, so keep them quick and avoid blocking storage operations.
A multi-step agent invokes model hooks repeatedly; custom context insertion must
avoid duplicates.

`MessageAdded` observes new messages; `AgentFinished` observes successful SDK
completion; `AgentFailed` observes model, tool or session errors; `AgentEnded`
fires once for every run, whatever the outcome (see
[session persistence](../../session_persistence.md)). Agent completion does not
establish that an application's own validation and transaction have completed.

## Using AgentLoop directly

An application using `AgentLoop` loads history, retrieves memory, executes the
agent and persists accepted work itself. It chooses when to call `add()` or
`remember()`. Memory-manager agent settings do not automatically wire themselves
into a directly constructed loop.

**Next:** [Connect memory to your application lifecycle](06-production-lifecycle.md).
