"""Session persistence over a user-supplied asynchronous byte store."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Protocol

from sophons.errors import SessionPersistenceError
from sophons.memory.namespace import MemoryConfig
from sophons.models.messages import Message


class SessionStorage(Protocol):
    """Opaque session bytes. A missing key is ``None``."""

    async def get(self, key: str) -> bytes | None: ...
    async def set(self, key: str, value: bytes) -> None: ...
    async def delete(self, key: str) -> None: ...
    async def exists(self, key: str) -> bool: ...


class InMemorySessionStorage:
    """Process-local byte storage for development and small applications."""

    def __init__(self) -> None:
        self._values: dict[str, bytes] = {}

    async def get(self, key: str) -> bytes | None:
        return self._values.get(key)

    async def set(self, key: str, value: bytes) -> None:
        self._values[key] = bytes(value)

    async def delete(self, key: str) -> None:
        self._values.pop(key, None)

    async def exists(self, key: str) -> bool:
        return key in self._values


class FileSessionStorage:
    """Opaque-byte file adapter using atomic file replacement and hashed keys."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.directory / f"{digest}.json"

    async def get(self, key: str) -> bytes | None:
        def read():
            if not self.directory.is_dir():
                raise OSError("Session storage directory unavailable")
            try:
                return self._path(key).read_bytes()
            except FileNotFoundError:
                return None

        return await asyncio.to_thread(read)

    async def set(self, key: str, value: bytes) -> None:
        def write():
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as stream:
                    temporary = Path(stream.name)
                    stream.write(value)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, self._path(key))
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)

        await asyncio.to_thread(write)

    async def delete(self, key: str) -> None:
        await asyncio.to_thread(self._path(key).unlink, missing_ok=True)

    async def exists(self, key: str) -> bool:
        return await asyncio.to_thread(self._path(key).is_file)


class StorageSessionManager:
    """Persist one actor's configured conversation over ``SessionStorage``."""

    def __init__(self, *, config: MemoryConfig, storage: SessionStorage) -> None:
        if not isinstance(config, MemoryConfig):
            raise TypeError("config must be a MemoryConfig")
        if config.session_id is None:
            raise ValueError("MemoryConfig.session_id is required for session storage")
        self.config = config
        self.storage = storage

    def storage_key(self, session_id: str) -> str:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a nonempty string")
        if session_id != self.config.session_id:
            raise ValueError("session_id does not match this memory configuration")
        return json.dumps([self.config.actor_id, session_id], separators=(",", ":"))

    @staticmethod
    def _records(records) -> list[Message]:
        if not isinstance(records, list):
            raise TypeError("Session history must be a list")
        for item in records:
            if (
                not isinstance(item, dict)
                or item.get("role") not in {"user", "assistant", "system", "tool"}
                or not isinstance(item.get("content"), str)
                or not isinstance(item.get("metadata", {}), dict)
                or (item.get("id") is not None and not isinstance(item["id"], str))
            ):
                raise ValueError("Invalid session message")
        return [Message.from_dict(item) for item in records]

    async def load(self, session_id: str) -> list[Message]:
        try:
            body = await self.storage.get(self.storage_key(session_id))
            if body is None:
                return []
            if not isinstance(body, bytes):
                raise TypeError("Session storage must return bytes or None")
            return self._records(json.loads(body))
        except Exception as error:
            raise SessionPersistenceError("load") from error

    async def save(self, session_id: str, messages: list[Message]) -> None:
        try:
            if not isinstance(messages, list) or any(not isinstance(m, Message) for m in messages):
                raise TypeError("Session messages must be a list of Message instances")
            records = [message.to_dict() for message in messages]
            self._records(records)
            body = json.dumps(records, ensure_ascii=False, allow_nan=False).encode("utf-8")
            await self.storage.set(self.storage_key(session_id), body)
        except Exception as error:
            raise SessionPersistenceError("save") from error

    async def delete(self, session_id: str) -> None:
        try:
            await self.storage.delete(self.storage_key(session_id))
        except Exception as error:
            raise SessionPersistenceError("delete") from error

    async def exists(self, session_id: str) -> bool:
        try:
            return await self.storage.exists(self.storage_key(session_id))
        except Exception as error:
            raise SessionPersistenceError("exists") from error
