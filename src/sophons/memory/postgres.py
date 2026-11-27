"""PostgreSQL persistence adapters for Sophons memory."""
from __future__ import annotations

import re
from typing import Any, Protocol

from sophons.errors import SessionPersistenceError


class AsyncPostgresClient(Protocol):
    """Small database contract implemented by an ``asyncpg`` pool or connection."""

    async def execute(self, query: str, *args: Any) -> Any: ...

    async def fetchval(self, query: str, *args: Any) -> Any: ...


class PostgresSessionStorage:
    """Store opaque session bytes in PostgreSQL.

    The application owns the database client and its lifecycle. Calls use
    asyncpg-style ``$1`` parameters. Writes are last-writer-wins, matching the
    in-memory and file session-storage adapters.
    """

    def __init__(
        self,
        client: AsyncPostgresClient,
        *,
        schema: str = "public",
        table: str = "sophons_sessions",
    ) -> None:
        for identifier in (schema, table):
            if not re.fullmatch(r"[a-z_][a-z0-9_]{0,62}", identifier):
                raise ValueError(
                    "PostgreSQL schema and table names must be lowercase SQL identifiers"
                )
        self.client = client
        self._table = f'"{schema}"."{table}"'

    @property
    def schema_sql(self) -> str:
        """DDL suitable for an application-managed migration."""
        return f"""
CREATE TABLE IF NOT EXISTS {self._table} (
    storage_key TEXT PRIMARY KEY,
    value BYTEA NOT NULL,
    revision BIGINT NOT NULL DEFAULT 1 CHECK (revision > 0),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
""".strip()

    async def initialize(self) -> None:
        """Create the storage table explicitly.

        Production applications may apply ``schema_sql`` through their normal
        migration system instead.
        """
        try:
            await self.client.execute(self.schema_sql)
        except Exception as error:
            raise SessionPersistenceError("initialize") from error

    async def get(self, key: str) -> bytes | None:
        try:
            self._validate_key(key)
            value = await self.client.fetchval(
                f"SELECT value FROM {self._table} WHERE storage_key = $1",
                key,
            )
            if value is None:
                return None
            if not isinstance(value, (bytes, bytearray, memoryview)):
                raise TypeError("PostgreSQL session value must be bytes")
            return bytes(value)
        except Exception as error:
            raise SessionPersistenceError("load") from error

    async def set(self, key: str, value: bytes) -> None:
        try:
            self._validate_key(key)
            if not isinstance(value, bytes):
                raise TypeError("Session value must be bytes")
            await self.client.execute(
                f"""
INSERT INTO {self._table} AS current (storage_key, value)
VALUES ($1, $2)
ON CONFLICT (storage_key) DO UPDATE SET
    value = EXCLUDED.value,
    revision = current.revision + 1,
    updated_at = clock_timestamp()
""".strip(),
                key,
                value,
            )
        except Exception as error:
            raise SessionPersistenceError("save") from error

    async def delete(self, key: str) -> None:
        try:
            self._validate_key(key)
            await self.client.execute(
                f"DELETE FROM {self._table} WHERE storage_key = $1",
                key,
            )
        except Exception as error:
            raise SessionPersistenceError("delete") from error

    async def exists(self, key: str) -> bool:
        try:
            self._validate_key(key)
            exists = await self.client.fetchval(
                f"SELECT EXISTS (SELECT 1 FROM {self._table} WHERE storage_key = $1)",
                key,
            )
            if not isinstance(exists, bool):
                raise TypeError("PostgreSQL EXISTS query must return bool")
            return exists
        except Exception as error:
            raise SessionPersistenceError("exists") from error

    @staticmethod
    def _validate_key(key: str) -> None:
        if not isinstance(key, str) or not key:
            raise ValueError("Session storage key must be a nonempty string")
