"""PostgreSQL adapter contracts; live tests use a dedicated opt-in database."""
from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
import pytest_asyncio

from sophons.agents import Agent
from sophons.errors import SessionPersistenceError
from sophons.models.messages import Message
from sophons_postgresql_session_manager import AsyncpgClient, PostgresSessionManager


class Pool:
    def __init__(self):
        self.connection = SimpleNamespace(execute=AsyncMock(), fetchrow=AsyncMock())

    @asynccontextmanager
    async def acquire(self):
        yield self.connection


def test_constructor_has_no_io_and_validates_identifiers():
    pool = Pool()
    manager = PostgresSessionManager(client=AsyncpgClient(pool), namespace=("user", "one"))
    assert "sophons_sessions" in manager.schema_sql
    pool.connection.execute.assert_not_called()
    for namespace in [(), ("",), (None,), "user"]:
        with pytest.raises(ValueError):
            PostgresSessionManager(client=AsyncpgClient(pool), namespace=namespace)
    for table in ['sessions; DROP TABLE users', 'mixed-Case', 'a' * 64]:
        with pytest.raises(ValueError):
            PostgresSessionManager(client=AsyncpgClient(pool), namespace=("user",), table=table)


@pytest.mark.asyncio
async def test_missing_session_is_empty_and_query_is_scoped():
    pool = Pool()
    pool.connection.fetchrow.return_value = None
    manager = PostgresSessionManager(client=AsyncpgClient(pool), namespace=("user", "one"))
    assert await manager.load("chat/42") == []
    query, namespace, session_id = pool.connection.fetchrow.call_args.args
    assert "namespace = $1" in query and "session_id = $2" in query
    assert json.loads(namespace) == ["user", "one"] and session_id == "chat/42"
    assert not await manager.exists("chat/42")


@pytest.mark.asyncio
@pytest.mark.parametrize("data", ["invalid json", {}, [{"role": "unknown", "content": "x"}],
    [{"role": "user", "content": 7}], [{"role": "user", "content": "x", "metadata": None}]])
async def test_corruption_is_an_explicit_load_failure(data):
    pool = Pool()
    pool.connection.fetchrow.return_value = {"messages": data, "revision": 1}
    manager = PostgresSessionManager(client=AsyncpgClient(pool), namespace=("user", "one"))
    with pytest.raises(SessionPersistenceError) as error:
        await manager.load("chat")
    assert error.value.operation == "load"


@pytest.mark.asyncio
async def test_database_failure_has_safe_operation_message(caplog):
    pool = Pool()
    pool.connection.fetchrow.side_effect = OSError("PRIVATE_DSN_AND_HISTORY")
    manager = PostgresSessionManager(client=AsyncpgClient(pool), namespace=("user", "one"))
    with pytest.raises(SessionPersistenceError) as error:
        await manager.load("chat")
    assert "PRIVATE_DSN" not in str(error.value) + caplog.text
    assert isinstance(error.value.__cause__, OSError)


@pytest.mark.asyncio
async def test_invalid_save_does_not_touch_storage():
    pool = Pool()
    manager = PostgresSessionManager(client=AsyncpgClient(pool), namespace=("user", "one"))
    with pytest.raises(SessionPersistenceError):
        await manager.save("chat", [Message(role="user", content="x", metadata={"bad": object()})])
    pool.connection.fetchrow.assert_not_called()


@pytest_asyncio.fixture
async def live_store():
    dsn = os.getenv("SOPHONS_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("Set SOPHONS_TEST_POSTGRES_DSN to a dedicated test database")
    asyncpg = pytest.importorskip("asyncpg")
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=4, command_timeout=10)
    table = "test_sophons_sessions_" + uuid4().hex
    manager = PostgresSessionManager(client=AsyncpgClient(pool), namespace=("user", "one"), table=table)
    try:
        await manager.initialize()
        yield pool, table, manager
    finally:
        async with pool.acquire() as connection:
            await connection.execute(f'DROP TABLE IF EXISTS "{table}"')
        await pool.close()


@pytest.mark.asyncio
async def test_live_roundtrip_and_reopening(live_store):
    pool, table, manager = live_store
    messages = [Message(role="user", content="Unicode: café ☕", id="message-1",
                        metadata={"tool_calls": [{"name": "lookup", "input": {"value": 1}}]})]
    assert await manager.load("chat") == []
    await manager.save("chat", messages)
    reopened = PostgresSessionManager(client=AsyncpgClient(pool), namespace=("user", "one"), table=table)
    assert await reopened.load("chat") == messages
    assert await reopened.exists("chat")
    await reopened.save("chat", messages + [Message(role="assistant", content="Done")])
    assert len(await manager.load("chat")) == 2
    await reopened.delete("chat")
    await reopened.delete("chat")
    assert not await manager.exists("chat")


@pytest.mark.asyncio
async def test_live_namespaces_and_distinct_session_ids(live_store):
    pool, table, manager = live_store
    other = PostgresSessionManager(client=AsyncpgClient(pool), namespace=("user", "two"), table=table)
    await manager.save("chat/a", [Message(role="user", content="First")])
    await manager.save("chat_a", [Message(role="user", content="Second")])
    assert await other.load("chat/a") == []
    assert not await other.exists("chat/a")
    await other.delete("chat/a")
    assert (await manager.load("chat/a"))[0].content == "First"
    assert (await manager.load("chat_a"))[0].content == "Second"
    await other.save("chat/a", [Message(role="user", content="Other owner")])
    assert (await manager.load("chat/a"))[0].content == "First"


@pytest.mark.asyncio
async def test_live_concurrent_writers_cannot_silently_overwrite(live_store):
    pool, table, first = live_store
    await first.save("chat", [Message(role="user", content="Initial")])
    second = PostgresSessionManager(client=AsyncpgClient(pool), namespace=("user", "one"), table=table)
    await first.load("chat")
    await second.load("chat")
    outcomes = await asyncio.gather(
        first.save("chat", [Message(role="user", content="Writer A")]),
        second.save("chat", [Message(role="user", content="Writer B")]),
        return_exceptions=True,
    )
    assert sum(isinstance(item, SessionPersistenceError) for item in outcomes) == 1
    assert sum(item is None for item in outcomes) == 1
    assert (await first.load("chat"))[0].content in {"Writer A", "Writer B"}


@pytest.mark.asyncio
async def test_live_cold_start_conflict_and_deleted_session_not_restored(live_store):
    pool, table, first = live_store
    stale = PostgresSessionManager(client=AsyncpgClient(pool), namespace=("user", "one"), table=table)
    await first.load("chat")
    await stale.load("chat")
    await first.save("chat", [Message(role="user", content="Winner")])
    with pytest.raises(SessionPersistenceError):
        await stale.save("chat", [Message(role="user", content="Stale")])
    await stale.load("chat")
    await first.delete("chat")
    with pytest.raises(SessionPersistenceError):
        await stale.save("chat", [Message(role="user", content="Resurrection")])
    assert not await first.exists("chat")


@pytest.mark.asyncio
async def test_live_corrupted_record_is_not_a_new_session(live_store):
    pool, table, manager = live_store
    await manager.save("chat", [Message(role="user", content="Original")])
    async with pool.acquire() as connection:
        await connection.execute(
            f'UPDATE "{table}" SET messages = $1::jsonb',
            '[{"role": "unknown", "content": "Broken"}]',
        )
    with pytest.raises(SessionPersistenceError):
        await manager.load("chat")


@pytest.mark.asyncio
async def test_live_agent_continues_session_after_manager_reconstruction(live_store):
    pool, table, manager = live_store
    class Model:
        def invoke(self, messages, tools=None):
            return Message(role="assistant", content="Acknowledged")
    first = await Agent(model=Model(), session_manager=manager).run("First question", session_id="chat")
    assert first.success
    reopened = PostgresSessionManager(client=AsyncpgClient(pool), namespace=("user", "one"), table=table)
    second = await Agent(model=Model(), session_manager=reopened).run("Follow-up", session_id="chat")
    assert second.success and len(await reopened.load("chat")) == 4


@pytest.mark.asyncio
async def test_live_delete_and_recreate_does_not_accept_old_revision(live_store):
    pool, table, manager = live_store
    stale = PostgresSessionManager(client=AsyncpgClient(pool), namespace=("user", "one"), table=table)
    await manager.save("chat", [Message(role="user", content="First generation")])
    await stale.load("chat")
    await manager.delete("chat")
    await manager.save("chat", [Message(role="user", content="New generation")])
    with pytest.raises(SessionPersistenceError):
        await stale.save("chat", [Message(role="user", content="Old writer")])
    assert (await manager.load("chat"))[0].content == "New generation"


@pytest.mark.asyncio
async def test_injected_database_client_needs_no_pool():
    client = SimpleNamespace(execute=AsyncMock(), fetchrow=AsyncMock(return_value=None))
    manager = PostgresSessionManager(client=client, namespace=("user", "one"))
    await manager.initialize()
    assert await manager.load("new-session") == []
    assert not await manager.exists("new-session")
    client.execute.assert_awaited_once()
