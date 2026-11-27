# PostgreSQL session persistence

`PostgresSessionStorage` is the PostgreSQL equivalent of
`InMemorySessionStorage` and `FileSessionStorage`. It stores opaque conversation
bytes while `StorageSessionManager` owns serialization and actor/session keys.

## Install

```bash
pip install "sophons[postgres]"
```

Sophons does not create or close the database pool. The application owns that
resource for its full lifecycle.

## Configure

```python
import asyncpg

from sophons.agents import Agent
from sophons.memory import (
    MemoryConfig,
    PostgresSessionStorage,
    StorageSessionManager,
)

pool = await asyncpg.create_pool("postgresql://user:password@localhost/app")

config = MemoryConfig(
    actor_id="user-42",
    session_id="chat-7",
    namespace="/preferences/{actorId}/",
)
storage = PostgresSessionStorage(pool)
sessions = StorageSessionManager(config=config, storage=storage)

agent = Agent(model=model, session_manager=sessions)
result = await agent.run("Hello", session_id=config.session_id)
```

An `asyncpg` pool already provides the `execute` and `fetchval` methods required
by `PostgresSessionStorage`. Another asynchronous PostgreSQL client can be used
when it implements the same small interface and accepts `$1` parameters.

## Schema lifecycle

For local development, initialize explicitly:

```python
await storage.initialize()
```

In production, apply `storage.schema_sql` through the application's migration
system. Construction performs no database I/O, and request handlers should not
run schema migrations.

The default table is `public.sophons_sessions`:

| Column | Purpose |
|---|---|
| `storage_key` | Encoded actor and session identity |
| `value` | Serialized conversation bytes |
| `revision` | Monotonic write counter |
| `updated_at` | Time of the latest write |

Writes currently use last-writer-wins semantics, matching file and in-memory
session storage. Applications that allow concurrent turns for the same session
must serialize those turns or add an optimistic-concurrency layer.

## Direct storage operations

```python
await storage.set("key", b"serialized session")
value = await storage.get("key")
assert await storage.exists("key")
await storage.delete("key")
```

Normally applications use `StorageSessionManager`, rather than constructing
storage keys or serializing messages themselves. Database failures surface as
`SessionPersistenceError` and the supplied pool remains application-owned.
