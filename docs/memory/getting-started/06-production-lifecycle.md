# 6. Connect memory to your application lifecycle

Use this chapter when connecting configured Sophons memory to real users and
application-owned results. Your application supplies identity, persistence and
rules for accepting, correcting and deleting remembered information.

## Bind memory to an authenticated actor

Pass the actor ID from your authenticated application context. Use namespace
templates to describe the kind of memory and whether it belongs to an actor or
one session:

```python
from sophons.memory import MemoryConfig

config = MemoryConfig(
    actor_id=authenticated_user.id,
    session_id="chat-42",
    namespace="/preferences/{actorId}/",
)
```

Sophons resolves `config.resolved_namespace` to
`("preferences", authenticated_user.id)`. Use
`/summaries/{actorId}/{sessionId}/` for session-specific summaries. The config
does not authenticate users or recheck changed access automatically; the
application and backend must still enforce current authorization.

## Choose the acceptance boundary

The high-level agent can coordinate session saving and automatic extraction.
An application that accepts results after agent execution should configure its
`MemoryManager` with `config=config` and `extract_after_run=False`, then call
`memory.add()` only after accepting the interaction.

Then connect extraction to application acceptance:

```python
from sophons.models.messages import Message

async def handle_message(agent, memory, config, user_input):
    result = await agent.run(
        user_input,
        session_id=config.session_id,
        persist=False,
    )
    if not result.success:
        return result

    # Application-defined validation and durable acceptance.
    await accept_and_persist(result)

    await memory.add([
        Message(role="user", content=user_input),
        Message(role="assistant", content=result.message),
    ])
    return result
```

`accept_and_persist` is your application operation, not a Sophons method. This
example extracts from the user's statement. Your strategy decides which source
messages are eligible; generated answers are not automatically verified facts.

With `persist=False`, Sophons may load existing session context but does not save
the candidate turn or automatically extract it. The application remains responsible
for committing its canonical conversation record. A later run can load that record
through an application-owned `SessionManager` adapter.

## Handle a failed memory update separately

Once an application has accepted a response, decide how an extraction failure should
be surfaced. For example, keep the accepted answer and report the memory failure:

```python
import asyncio

try:
    async with asyncio.timeout(20):
        extracted = await memory.add(eligible_messages)
except Exception:
    report_memory_failure()
else:
    if extracted.skipped_reason:
        report_memory_skipped(extracted.skipped_reason)
```

The reporting functions and `eligible_messages` are application-defined. Preserve
cancellation rather than swallowing it, and avoid exposing source text or raw
backend errors through user-visible reporting. Timeouts require dependencies that
cooperate with cancellation; they do not stop already-started blocking work.

An extractor can return a skipped result instead of raising an exception. Read the
result before claiming that information was learned. Storage errors and partial
writes depend on your supplied backend's guarantees; avoid blindly retrying a whole
extraction after an ambiguous outcome.

## Inspect and correct a memory

List the store's records to show what has been retained:

```python
entries = store.list(namespace)
```

Store a corrected preference using the same scoped key and type:

```python
from sophons.memory import MemoryEntry

await memory.remember(MemoryEntry(
    namespace=namespace,
    key="answer_style",
    memory_type="preference",
    content="Detailed answers with examples",
    metadata={"source": "user_correction"},
))
```

The current store detects changed content for a conflicting key/type and invalidates
superseded entries. Your storage must support the history behavior you require.
For conflicting factual statements, define attribution and conflict rules rather
than assuming the newest assertion is true. Corrections are scoped to the same
owner and context as the original information.

## Stop recalling or remove information

Use invalidation when a record should remain for history but stop being recalled:

```python
changed = store.invalidate(namespace, "answer_style")
```

Use deletion to request removal through the configured storage and retrievers:

```python
store.delete(namespace, "answer_style")
```

Invalidation and deletion are store operations, not methods on `MemoryManager`.
These interfaces are synchronous. Handle blocking I/O appropriately in async
applications.

A store delegates deletion to your backend and removes the located entry from its
retrievers. Do not assume this removes every historical version, backup or derived
copy. Define and verify backend deletion semantics, source retention and index/cache
cleanup for the application's requirements.

## Expiration and provenance

A prepared entry can carry expiration and source metadata:

```python
from datetime import datetime, timedelta, timezone

entry = MemoryEntry(
    namespace=namespace,
    key="temporary_preference",
    memory_type="preference",
    content="Use brief answers for this task",
    expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
    metadata={"source_session_id": session_id},
)
await memory.remember(entry)
```

Expiration marks an entry stale; it does not itself erase data from storage. Ensure
your retriever excludes expired or invalidated records. Explicit storage reads and
the store's fallback listing/search behavior must be assessed separately. The
walkthrough supplies a lexical retriever and restores only active entries.

Record source identifiers, extraction version and relevant timestamps when your
application needs to explain or remove derived information. Metadata is supplied
by the application or extractor; the SDK does not automatically establish a full
provenance chain.

## Verify the supplied dependencies

| Behavior | Check |
|---|---|
| Persistence | Reopen storage and resume the session |
| Retrieval | Reconstruct the manager/index and recall the expected entries |
| Isolation | Test separate actors, namespaces and direct ID lookups |
| Correction | Confirm the old value is no longer recalled |
| Deletion | Check records, historical versions and retriever indexes |
| Expiration | Verify expired records are excluded from recall |
| Failure | Distinguish a missing session from unavailable or corrupt storage |
| Concurrency | Verify duplicate and overlapping writes follow backend policy |

Sophons defines the operations. Your supplied implementations determine their
transaction, durability, concurrency and scheduling guarantees.
