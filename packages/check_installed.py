import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

import sophons_postgresql_session_manager
import sophons
from sophons.memory import (
    FileSessionStorage,
    InMemoryStorage,
    LexicalRetriever,
    MemoryConfig,
    MemoryEntry,
    MemoryManager,
    MemoryStore,
    MemoryStoreConfig,
    StorageSessionManager,
)
from sophons_postgresql_session_manager import PostgresSessionManager

from sophons.agents import Agent
from sophons.models.messages import Message

repository = Path(__file__).resolve().parents[1]
for module in (sophons, sophons_postgresql_session_manager):
    assert not Path(module.__file__).resolve().is_relative_to(repository), (
        "Expected installed wheel, not repository source"
    )


class Model:
    def invoke(self, messages, tools=None):
        assert "Brief answers with examples" in messages[-1].content
        return Message(role="assistant", content="Understood")


class Client:
    async def execute(self, query, *args):
        return "CREATE TABLE"

    async def fetchrow(self, query, *args):
        return None


async def run(directory):
    config = MemoryConfig(
        actor_id="demo",
        session_id="one",
        namespace="/preferences/{actorId}/",
    )
    sessions = StorageSessionManager(config=config, storage=FileSessionStorage(directory))
    store = MemoryStore(
        storage=InMemoryStorage(),
        retrievers=[LexicalRetriever()],
        namespace_policy=config,
    )
    memory = MemoryManager(
        config=config,
        stores=[MemoryStoreConfig(name="main", description="Preferences", store=store)],
        extract_after_run=False,
    )
    await memory.remember(
        MemoryEntry(
            namespace=config.resolved_namespace,
            memory_type="preference",
            key="style",
            content="Brief answers with examples",
        )
    )
    result = await Agent(
        model=Model(), session_manager=sessions, memory_manager=memory
    ).run("What answer style?", session_id="one")
    assert result.success and len(await sessions.load("one")) == 2
    sessions = PostgresSessionManager(client=Client(), namespace=("user", "demo"))
    await sessions.initialize()
    assert await sessions.load("new") == []
    assert "generation UUID" in sessions.schema_sql


with TemporaryDirectory(prefix="sophons-wheel-smoke-") as directory:
    asyncio.run(run(Path(directory)))
print(
    "Clean installed wheels: memory recall, agent integration, session persistence and packaged migration passed"
)
