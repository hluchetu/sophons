"""Local walkthrough of Sophons session persistence and long-term memory."""
from __future__ import annotations

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from sophons.agents import FileSessionManager
from sophons.memory import (
    LexicalRetriever,
    MemoryEntry,
    MemoryExtractionRequest,
    MemoryExtractionResult,
    MemoryManager,
    MemoryStore,
    MemoryStoreConfig,
    SQLiteMemoryStorage,
)
from sophons.models.messages import Message

NAMESPACE = ("user", "demo-user", "preferences")
STATEMENT = "I prefer brief answers with examples."


class DemoExtractor:
    """Scripted extractor: learn one known preference, with no LLM call."""

    async def extract(self, request: MemoryExtractionRequest) -> MemoryExtractionResult:
        if any(m.role == "user" and m.content == STATEMENT for m in request.messages):
            return MemoryExtractionResult(entries=[MemoryEntry(
                namespace=request.namespace,
                key="answer_style",
                memory_type="preference",
                content=STATEMENT,
                metadata={"source_session_id": "chat-a", "demo": True},
            )])
        return MemoryExtractionResult(entries=[], skipped_reason="No demo preference found")


def manager(storage: SQLiteMemoryStorage) -> MemoryManager:
    lexical = LexicalRetriever()
    # The lexical index is in memory. Rehydrate it when reopening persistent storage.
    for entry in storage.list(NAMESPACE):
        if entry.is_active:
            lexical.add(entry)
    return MemoryManager(stores=[MemoryStoreConfig(
        name="demo", description="Local learning store",
        store=MemoryStore(storage=storage, retrievers=[lexical]),
    )], extractor=DemoExtractor(), namespace=NAMESPACE, extract_after_run=False)


async def walkthrough(directory: Path) -> None:
    sessions = FileSessionManager(directory / "sessions")
    messages = [Message(role="user", content=STATEMENT),
                Message(role="assistant", content="Understood.")]
    await sessions.save("chat-a", messages)
    print(f"Chat A saved: {len(await sessions.load('chat-a'))} messages")

    storage = SQLiteMemoryStorage(directory / "memories.sqlite")
    try:
        result = await manager(storage).add(messages=[messages[0]], namespace=NAMESPACE)
        print(f"Extracted: {len(result.entries)} preference")
    finally:
        storage.close()

    # Reconstruct both persistence adapters, as after an application restart.
    sessions = FileSessionManager(directory / "sessions")
    storage = SQLiteMemoryStorage(directory / "memories.sqlite")
    try:
        memory = manager(storage)
        prior = await sessions.load("chat-a")
        print(f"After reopening: chat A still has {len(prior)} messages")
        print(f"Chat B has no transcript yet: {len(await sessions.load('chat-b'))} messages")
        found = await memory.search("brief answers examples", NAMESPACE)
        assert len(prior) == 2 and len(found) == 1
        print(f"Chat B recalls: {found[0].content}")
        other = ("user", "another-user", "preferences")
        other_results = await memory.search("brief answers examples", other)
        assert not other_results
        print(f"Another actor recalls: {len(other_results)} records")
    finally:
        storage.close()


def main() -> None:
    with TemporaryDirectory(prefix="sophons-memory-learning-") as directory:
        asyncio.run(walkthrough(Path(directory)))


if __name__ == "__main__":
    main()
