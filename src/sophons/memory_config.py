"""Shared configuration for agent memory identity and behavior."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

NamespaceResolver = Callable[[str, str | None], tuple[str, ...]]


def resolve_memory_namespace(
    template: str, *, actor_id: str, session_id: str,
) -> tuple[str, ...]:
    if not isinstance(actor_id, str) or not actor_id.strip():
        raise ValueError("actor_id must be a nonempty string")
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id must be a nonempty string")
    if not isinstance(template, str) or not template.startswith("/") or not template.endswith("/"):
        raise ValueError("namespace must start and end with '/'")
    resolved = template.replace("{actorId}", actor_id).replace("{sessionId}", session_id)
    if "{" in resolved or "}" in resolved:
        raise ValueError("namespace supports only {actorId} and {sessionId} placeholders")
    parts = tuple(part for part in resolved.split("/") if part)
    if not parts:
        raise ValueError("namespace must contain at least one segment")
    return parts


@dataclass(frozen=True, kw_only=True)
class MemoryConfig:
    """Actor/session identity plus controls for how an agent uses memory."""

    actor_id: str | None = None
    session_id: str | None = None
    namespace: str | tuple[str, ...] | None = None
    namespace_resolver: NamespaceResolver | None = None
    inject: bool = True
    inject_limit: int = 5
    extract_after_run: bool = True
    add_search_tool: bool = False
    add_write_tool: bool = False
    context_header: str = "Relevant long-term memory:"
    resolved_namespace: tuple[str, ...] | None = field(init=False)

    def __post_init__(self) -> None:
        resolved = None
        if isinstance(self.namespace, tuple):
            if not self.namespace or any(
                not isinstance(part, str) or not part.strip() for part in self.namespace
            ):
                raise ValueError("namespace must contain nonempty strings")
            resolved = self.namespace
        elif isinstance(self.namespace, str):
            resolved = resolve_memory_namespace(
                self.namespace,
                actor_id=self.actor_id or "",
                session_id=self.session_id or "",
            )
        elif self.namespace is not None:
            raise TypeError("namespace must be a template string, tuple, or None")
        object.__setattr__(self, "resolved_namespace", resolved)

    def resolve_namespace(self, input: str, session_id: str | None) -> tuple[str, ...] | None:
        if self.namespace_resolver is not None:
            return self.namespace_resolver(input, session_id)
        if self.resolved_namespace is not None:
            return self.resolved_namespace
        if session_id:
            return ("session", session_id)
        return None

    def can_read(self, namespace: tuple[str, ...]) -> bool:
        return self.resolved_namespace is not None and namespace == self.resolved_namespace

    def can_write(self, namespace: tuple[str, ...]) -> bool:
        return self.resolved_namespace is not None and namespace == self.resolved_namespace
