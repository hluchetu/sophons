# Sophons PostgreSQL Session Manager

A separately installable session adapter. Supply a database client, then pass the
manager to a Sophons agent alongside `sophons.memory.MemoryManager`.

## Install locally

From the Sophons repository root:

```bash
python -m pip install -e .
python -m pip install -e "packages/sophons-postgresql-session-manager[asyncpg]"
```

This distribution has not been published to a package index. The driver extra is
optional when you supply your own compatible database client.

## Configure a client

```python
from sophons.agents import Agent
from sophons_postgresql_session_manager import AsyncpgClient, PostgresSessionManager

# Your application supplies an asyncpg-compatible pool.
client = AsyncpgClient(my_pool)
sessions = PostgresSessionManager(
    client=client,
    namespace=("user", "user-42"),
)
await sessions.initialize()  # Explicit local setup; use migrations in deployment.
agent = Agent(model=my_model, session_manager=sessions)
```

`PostgresClient` is the dependency contract: async `execute(query, *args)` and
`fetchrow(query, *args)` with PostgreSQL/asyncpg-style positional parameters.
`AsyncpgClient` borrows and returns connections internally. You can supply your own
client implementation without using this helper. Applications own and close the
underlying connections/pools, and enforce authenticated actor access.

## Migrations

The initial schema ships as `sophons_postgresql_session_manager/migrations/0001_sessions.sql`.
Apply it using your deployment migration tooling. `sessions.schema_sql` returns
it with a configured schema/table substituted. Construction performs no database
operations; initialization is explicit.

The table stores namespace, session ID, JSONB messages, revision, generation and
last-write time. This adapter persists message history rather than agent snapshots
or extracted long-term memories.

## Concurrency

Load an existing session before saving a replacement. Saves check the loaded
revision and session generation. Stale saves and concurrent cold-start conflicts
raise Sophons' `SessionPersistenceError`; reload and reconcile deliberately.
Use a manager per conversation execution. This adapter does not combine its writes
with an application's separate accepted-result transaction automatically.

## Tests

```bash
python -m pytest packages/sophons-postgresql-session-manager/tests
```

Live tests use `SOPHONS_TEST_POSTGRES_DSN` pointing to a dedicated test database.
They create and remove uniquely named tables. Without that setting, live checks
are skipped and driver-independent contract tests still run.
