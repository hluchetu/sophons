"""The database-client dependency and optional asyncpg-pool bridge."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol


class PostgresClient(Protocol):
    """Execute PostgreSQL statements with asyncpg-style $1 positional parameters.

    Each operation must finish its database transaction before returning. A client
    backed by a caller-owned transaction must be coordinated with the application.
    """

    async def execute(self, query: str, *args: Any) -> Any: ...
    async def fetchrow(self, query: str, *args: Any) -> Mapping[str, Any] | None: ...


class AsyncpgClient:
    """Borrow connections internally from a supplied asyncpg-compatible pool.

    The application creates and closes the pool. This bridge imports no driver and
    does not close the pool or hold a connection during agent/model execution.
    """

    def __init__(self, pool) -> None:
        self._pool = pool

    async def execute(self, query: str, *args: Any) -> Any:
        async with self._pool.acquire() as connection:
            return await connection.execute(query, *args)

    async def fetchrow(self, query: str, *args: Any) -> Mapping[str, Any] | None:
        async with self._pool.acquire() as connection:
            return await connection.fetchrow(query, *args)
