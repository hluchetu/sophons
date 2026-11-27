"""PostgreSQL conversation persistence using an application-supplied database client.

The client supplies asynchronous execute/fetchrow operations. This adapter imports
no database driver and never creates or closes the application's resources.
"""
from __future__ import annotations

import json
import re
from importlib.resources import files
from typing import Any
from uuid import UUID, uuid4

from sophons.errors import SessionPersistenceError
from sophons.models.messages import Message
from sophons_postgresql_session_manager.client import PostgresClient


class PostgresSessionManager:
    """SessionManager adapter with scoped history and optimistic revision checks.

    Supply a client and a server-authorized namespace. First load an existing session
    before saving it. A new manager can save a new session without loading it.
    Concurrent writers that loaded the same revision cannot both publish a save.
    Conflicts raise SessionPersistenceError; callers must reload/reconcile instead
    of blindly retrying an old history. Namespace scoping does not authenticate users.

    initialize() creates the table when explicitly requested. Deployments can apply
    schema_sql through migrations instead. Each save is one atomic SQL statement;
    it does not participate in an application's separate database transaction.
    """

    def __init__(self, *, client: PostgresClient, namespace: tuple[str, ...],
                 schema: str = "public", table: str = "sophons_sessions") -> None:
        if (not isinstance(namespace, tuple) or not namespace
                or any(not isinstance(part, str) or not part.strip() for part in namespace)):
            raise ValueError("namespace must be a nonempty tuple of nonempty strings")
        for identifier in (schema, table):
            if not re.fullmatch(r"[a-z_][a-z0-9_]{0,62}", identifier):
                raise ValueError("Use lowercase SQL identifiers of at most 63 characters")
        self._client = client
        self.namespace = namespace
        self._namespace = json.dumps(namespace, separators=(",", ":"))
        self._table = f'"{schema}"."{table}"'
        self._revisions: dict[str, tuple[UUID, int]] = {}

    @property
    def schema_sql(self) -> str:
        """DDL for an existing schema; no implicit table creation during construction."""
        migration = files("sophons_postgresql_session_manager").joinpath(
            "migrations", "0001_sessions.sql"
        ).read_text(encoding="utf-8")
        return migration.replace('"public"."sophons_sessions"', self._table, 1)

    async def initialize(self) -> None:
        try:
            await self._client.execute(self.schema_sql)
        except Exception as error:
            raise SessionPersistenceError("initialize") from error

    @staticmethod
    def _session_id(session_id: str) -> None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a nonempty string")

    @staticmethod
    def _validate_records(records: Any) -> list[Message]:
        if not isinstance(records, list):
            raise TypeError("Session history must be a list")
        for item in records:
            if (not isinstance(item, dict)
                    or item.get("role") not in {"system", "user", "assistant", "tool"}
                    or not isinstance(item.get("content"), str)
                    or not isinstance(item.get("metadata", {}), dict)
                    or (item.get("id") is not None and not isinstance(item["id"], str))):
                raise ValueError("Invalid session message")
        return [Message.from_dict(item) for item in records]

    async def load(self, session_id: str) -> list[Message]:
        try:
            self._session_id(session_id)
            row = await self._client.fetchrow(
                f"SELECT messages, revision, generation FROM {self._table} "
                "WHERE namespace = $1 AND session_id = $2",
                self._namespace, session_id,
            )
            if row is None:
                self._revisions.pop(session_id, None)
                return []
            records = row["messages"]
            if isinstance(records, str):
                records = json.loads(records)
            messages = self._validate_records(records)
            revision = row["revision"]
            if type(revision) is not int or revision <= 0:
                raise ValueError("Invalid session revision")
            self._revisions[session_id] = (UUID(str(row["generation"])), revision)
            return messages
        except Exception as error:
            raise SessionPersistenceError("load") from error

    async def save(self, session_id: str, messages: list[Message]) -> None:
        try:
            self._session_id(session_id)
            if not isinstance(messages, list) or any(not isinstance(m, Message) for m in messages):
                raise ValueError("Session messages must be a list of Message instances")
            records = [message.to_dict() for message in messages]
            self._validate_records(records)
            body = json.dumps(records, ensure_ascii=False, allow_nan=False)
            # Capture before waiting for a connection: overlapping saves share the same
            # expected revision, so one must fail rather than discard the other's work.
            loaded = self._revisions.get(session_id)
            if loaded is None:
                row = await self._client.fetchrow(
                    f"INSERT INTO {self._table} (namespace, session_id, messages, revision, generation) "
                    "VALUES ($1, $2, $3::jsonb, 1, $4) ON CONFLICT (namespace, session_id) "
                    "DO NOTHING RETURNING revision, generation",
                    self._namespace, session_id, body, uuid4(),
                )
            else:
                row = await self._client.fetchrow(
                    f"UPDATE {self._table} SET messages = $3::jsonb, "
                    "revision = revision + 1, updated_at = clock_timestamp() "
                    "WHERE namespace = $1 AND session_id = $2 AND revision = $4 "
                    "AND generation = $5 "
                    "RETURNING revision, generation",
                    self._namespace, session_id, body, loaded[1], loaded[0],
                )
            if row is None:
                raise ValueError("Session revision conflict; reload before saving")
            self._revisions[session_id] = (row["generation"], row["revision"])
        except Exception as error:
            raise SessionPersistenceError("save") from error

    async def delete(self, session_id: str) -> None:
        try:
            self._session_id(session_id)
            await self._client.execute(
                f"DELETE FROM {self._table} WHERE namespace = $1 AND session_id = $2",
                self._namespace, session_id,
            )
            self._revisions.pop(session_id, None)
        except Exception as error:
            raise SessionPersistenceError("delete") from error

    async def exists(self, session_id: str) -> bool:
        try:
            self._session_id(session_id)
            row = await self._client.fetchrow(
                f"SELECT 1 FROM {self._table} WHERE namespace = $1 AND session_id = $2",
                self._namespace, session_id,
            )
            return row is not None
        except Exception as error:
            raise SessionPersistenceError("exists") from error
