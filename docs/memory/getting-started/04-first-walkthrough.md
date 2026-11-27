# 4. Your first memory example

Save a conversation, extract a preference and recall it from a new conversation.
This example uses existing Sophons implementations. You can later supply your
own storage, session persistence, retriever or extractor through the same interfaces.

## Run the example

From a Sophons checkout:

```bash
python -m pip install -e .
python docs/memory/getting-started/quickstart.py
```

The original SDK example runs locally with file sessions and SQLite memories. Its scripted
extractor recognizes one statement, so you can follow the behavior without model
credentials. It demonstrates the interfaces; model-based extraction uses
`LLMMemoryExtractor` with your configured model.

Sample output:

```text
Chat A saved: 2 messages
Extracted: 1 preference
After reopening: chat A still has 2 messages
Chat B has no transcript yet: 0 messages
Chat B recalls: I prefer brief answers with examples.
Another actor recalls: 0 records
```

The script uses a temporary directory, closes and reopens storage halfway through,
and cleans up afterward. The complete code is [quickstart.py](quickstart.py).

## Companion-package example

From a Sophons repository checkout, run:

```bash
python docs/memory/getting-started/quickstart.py
```

This example supplies session and long-term storage to managers sharing a
`MemoryConfig`. It reopens both stores to
verify persistence and recall. The following sections explain the underlying SDK
operations that remain supported.

## 1. Configure the dependencies

The example creates a session manager and a memory manager. The memory manager
contains a store, which receives storage and a retriever:

```python
from sophons.agents import FileSessionManager
from sophons.memory import (
    LexicalRetriever,
    MemoryManager,
    MemoryStore,
    MemoryStoreConfig,
    SQLiteMemoryStorage,
)

sessions = FileSessionManager(directory / "sessions")
storage = SQLiteMemoryStorage(directory / "memories.sqlite")
retriever = LexicalRetriever()

memory = MemoryManager(
    stores=[MemoryStoreConfig(
        name="main",
        description="User preferences",
        store=MemoryStore(storage=storage, retrievers=[retriever]),
    )],
    extractor=DemoExtractor(),
    namespace=("user", "demo-user", "preferences"),
    extract_after_run=False,
)
```

`directory` is the example's temporary path and `DemoExtractor` is defined in the
script. The flag leaves extraction under the example's explicit control.

## 2. Save the conversation

```python
from sophons.models.messages import Message

messages = [
    Message(role="user", content="I prefer brief answers with examples."),
    Message(role="assistant", content="Understood."),
]
await sessions.save("chat-a", messages)
```

The session manager preserves the conversation. Loading `chat-a` later returns
those messages; a new `chat-b` has its own history.

## 3. Extract a long-term memory

```python
namespace = ("user", "demo-user", "preferences")
result = await memory.add(
    messages=[messages[0]],
    namespace=namespace,
)
```

The extractor returns a preference entry. `MemoryStore` persists it and adds it
to the retriever. The SDK returns the extraction result so your application can
inspect what was learned or why extraction was skipped.

## 4. Recall it in another conversation

```python
entries = await memory.search(
    query="brief answers examples",
    namespace=namespace,
    limit=5,
)
```

The preference namespace stays the same across conversations. That is why chat B
can recall it without replaying chat A's transcript. A project-scoped memory would
use a project namespace instead.

## 5. Reopen storage

The script closes the store, creates fresh managers and loads the saved conversation.
Because this lexical retriever has an in-memory index, the script rebuilds that
index from persisted active records:

```python
for entry in storage.list(namespace):
    if entry.is_active:
        retriever.add(entry)
```

The storage retains the records; the retriever makes them searchable. A different
retriever may have its own persistent index and restoration behavior.

## Connect the same managers to an agent

After you understand these operations, attach configured managers:

```python
from sophons.agents import Agent

agent = Agent(
    model=my_model,
    session_manager=sessions,
    memory_manager=memory,
)
```

Configure `inject`, `inject_limit`, `extract_after_run`, `add_search_tool` and
`add_write_tool` on the memory manager to control automatic recall, extraction
and tools. These settings are introduced in the next chapter. In particular,
this example's `extract_after_run=False` keeps learning explicit until you change it.

## Supply your own implementations

Replace the session manager, storage, retriever or extractor independently.
The memory calls shown above stay the same. Follow your dependencies' persistence,
concurrency and async I/O requirements when connecting them to an application.

**Next:** [Configure agent memory behavior and hooks](05-agent-integration-and-hooks.md).
