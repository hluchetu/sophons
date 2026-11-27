# Sophons companion packages

These distributions are independently buildable and installable. They share the
existing Sophons interfaces; they do not require a hosted service.

| Package | Purpose |
|---|---|
| [sophons-postgresql-session-manager](sophons-postgresql-session-manager/README.md) | Optional PostgreSQL conversation persistence using a supplied database client |

Memory is built into the main `sophons` distribution and is imported from
`sophons.memory`. Only backend-specific adapters remain companion packages.

## Local installation

From the repository root:

```bash
python -m pip install -e .
python -m pip install -e "packages/sophons-postgresql-session-manager[asyncpg]"
```

These packages have not been published to an index. The driver extra is optional
when using a custom database client.

## Compose an existing session adapter with long-term memory

```python
from sophons.agents import Agent
from sophons.memory import MemoryConfig, MemoryManager, MemoryStore, MemoryStoreConfig
from sophons_postgresql_session_manager import PostgresSessionManager

config = MemoryConfig(
    actor_id="user-42",
    session_id="chat-42",
    namespace="/preferences/{actorId}/",
)
sessions = PostgresSessionManager(
    client=my_database_client,
    namespace=("user", config.actor_id),
)
store = MemoryStore(
    storage=my_memory_storage,
    retrievers=[my_retriever],
    namespace_policy=config,
)
memory = MemoryManager(
    config=config,
    stores=[MemoryStoreConfig(name="main", description="Preferences", store=store)],
    extractor=my_extractor,
)
agent = Agent(model=my_model, session_manager=sessions, memory_manager=memory)
```

The application supplies the `my_*` dependencies and applies the session-table
migration before using this configuration. The memory-storage backend remains
independent of the session database client.

## Build and test

```bash
uv build --wheel packages/sophons-postgresql-session-manager
python -m pytest packages/sophons-postgresql-session-manager/tests
```

Set `SOPHONS_TEST_POSTGRES_DSN` to a dedicated test database for live adapter tests.
The core Sophons imports remain compatible; backend adapters live in companion
packages rather than being required by the agent SDK.

## Release verification

The [memory package workflow](../.github/workflows/memory-packages.yml) runs
adapter tests and the core memory/session regression tests on Python 3.11, 3.12
and 3.13. Each job uses a dedicated PostgreSQL service so database tests run
rather than skip. It builds wheel and source distributions, validates their
metadata, and exercises installed wheels in a fresh environment, including the
packaged SQL migration and the memory quickstart.

To check installed wheels locally after building the distributions:

```bash
python -m venv /tmp/sophons-wheel-check
/tmp/sophons-wheel-check/bin/python -m pip install dist/*.whl
/tmp/sophons-wheel-check/bin/python -I packages/check_installed.py
```

The workflow verifies changes; publishing remains a separate maintainer action.
Before publishing, select release versions and ensure each companion package's
Sophons dependency ranges match the core version being released.
