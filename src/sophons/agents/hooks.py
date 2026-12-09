from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from inspect import iscoroutinefunction, signature
from typing import Any, TypeAlias, TypeVar, cast, get_type_hints

from sophons.agents.responses import AgentResult, ToolResult, ToolUse
from sophons.models.messages import Message

logger = logging.getLogger(__name__)

# ── Events ─────────────────────────────────────────────────────────────────────


@dataclass
class AgentStarted:
    """Fired when agent.run() is called."""

    input: str
    session_id: str | None = None


@dataclass
class AgentFinished:
    """Fired when agent.run() completes successfully."""

    result: AgentResult
    session_id: str | None = None


@dataclass
class AgentFailed:
    """Fired when agent.run() fails with an unrecoverable error.

    Only model, tool or session errors fire this, and before history is saved. To see
    every run's outcome (limits, guardrails and cancellation too), use ``AgentEnded``.
    """

    error: Exception
    step: int
    session_id: str | None = None


@dataclass
class AgentEnded:
    """Fired exactly once when a run ends, whatever the outcome.

    That covers success, guardrail blocks, run limits (steps, model or tool calls,
    tokens, time), model or tool errors, session errors and cancellation. It fires
    after history is saved, so ``result.user_message_id`` and
    ``result.assistant_message_id`` name the stored messages; they are ``None`` when
    nothing was saved. When the run is cancelled the event fires before the
    ``CancelledError`` reaches the caller, with ``stop_reason`` ``CANCELLED`` and the
    usage spent so far. Use this event for per-run records: cost, latency, outcome.
    """

    result: AgentResult
    session_id: str | None = None


@dataclass
class BeforeModelCall:
    """Fired just before the model is called."""

    messages: list[Message]
    step: int


@dataclass
class AfterModelCall:
    """Fired after the model returns a response."""

    message: Message
    step: int
    duration_ms: float


@dataclass
class ModelStreamed:
    """Fired for each event of a streamed model response.

    The loop streams a model call only while something listens for this event
    or an ``Agent.stream()`` is consuming the run. Callbacks run on the thread
    reading the stream, so they must be quick and thread-safe.
    """

    event: Any
    step: int


@dataclass
class BeforeToolCall:
    """Fired just before a tool is executed."""

    tool_use: ToolUse
    step: int


@dataclass
class AfterToolCall:
    """Fired after a tool finishes executing."""

    tool_use: ToolUse
    tool_result: ToolResult
    step: int
    duration_ms: float


@dataclass
class MessageAdded:
    """Fired every time a message is added to the conversation."""

    message: Message
    step: int


AgentHookEvent: TypeAlias = (
    AgentStarted
    | AgentFinished
    | AgentFailed
    | AgentEnded
    | BeforeModelCall
    | AfterModelCall
    | ModelStreamed
    | BeforeToolCall
    | AfterToolCall
    | MessageAdded
)


_AGENT_HOOK_EVENT_TYPES = (
    AgentStarted,
    AgentFinished,
    AgentFailed,
    AgentEnded,
    BeforeModelCall,
    AfterModelCall,
    ModelStreamed,
    BeforeToolCall,
    AfterToolCall,
    MessageAdded,
)

HookEventT = TypeVar("HookEventT", bound=AgentHookEvent)
HookCallback: TypeAlias = Callable[[HookEventT], None]
HookEventType: TypeAlias = type[AgentHookEvent]


# ── HookRegistry ───────────────────────────────────────────────────────────────


class HookRegistry:
    """
    Registry of lifecycle hooks for the agent loop.

    The agent loop fires events at key checkpoints.
    Any code that registers a hook gets called when that event fires.

    Callbacks are plain functions called inline, so keep them quick: to do slow or
    async work (a database write, an HTTP call), schedule it from the callback, for
    example with ``asyncio.get_running_loop().create_task(...)``, and keep a reference
    to the task. ``async def`` callbacks are refused because nothing would await them.

    A callback that raises is logged and skipped, so observing a run can never break
    it. Pass ``raise_errors=True`` (useful in tests) to let callback errors propagate.

    Usage:
        hooks = HookRegistry()

        # register a hook
        hooks.register(AfterModelCall, lambda e: print(f"step {e.step}"))

        # the loop fires events
        hooks.invoke(AfterModelCall(message=msg, step=1, duration_ms=120.0))

        # check if anyone is listening
        hooks.has_hooks(AfterModelCall)

        # remove hooks for an event
        hooks.deregister(AfterModelCall)
    """

    def __init__(self, *, raise_errors: bool = False) -> None:
        self._hooks: dict[HookEventType, list[Callable[[Any], None]]] = {}
        self._raise_errors = raise_errors

    def register(
        self,
        event_type: HookEventType | list[HookEventType],
        callback: Callable[[Any], None],
    ) -> None:
        """
        Register a callback for one or more event types.

        Args:
            event_type: A single event type or a list of event types.
            callback:   A callable that accepts the event as its only argument.

        Example:
            hooks.register(AfterModelCall, my_logger)
            hooks.register([BeforeToolCall, AfterToolCall], my_tracer)
        """
        if iscoroutinefunction(callback):
            raise TypeError(
                "Hook callbacks must be plain functions: nothing awaits an async "
                "callback. Schedule async work from a plain callback instead."
            )
        types = event_type if isinstance(event_type, list) else [event_type]
        for t in types:
            self._hooks.setdefault(t, []).append(callback)

    def add(self, callback: HookCallback[HookEventT]) -> None:
        """
        Register a callback by inferring its event type annotation.

        Example:
            def on_after_model(event: AfterModelCall) -> None:
                print(event.step)

            hooks.add(on_after_model)
        """
        event_type = self._infer_event_type(callback)
        self.register(event_type, callback)

    def _infer_event_type(self, callback: HookCallback[HookEventT]) -> type[HookEventT]:
        hints = get_type_hints(callback)

        for parameter_name in signature(callback).parameters:
            event_type = hints.get(parameter_name)
            if event_type is None:
                continue
            if (
                not isinstance(event_type, type)
                or event_type not in _AGENT_HOOK_EVENT_TYPES
            ):
                raise TypeError(
                    "Hook event annotation must be an agent hook event type"
                )
            return cast(type[HookEventT], event_type)

        raise TypeError("Hook callback must annotate its event parameter")

    def invoke(self, event: AgentHookEvent) -> None:
        """
        Invoke all callbacks registered for this event type.

        Args:
            event: The event instance to pass to each callback.

        Example:
            hooks.invoke(AgentStarted(input="hello"))
        """
        callbacks = self._hooks.get(type(event), [])
        for callback in list(callbacks):
            try:
                callback(event)
            except Exception:
                if self._raise_errors:
                    raise
                logger.exception(
                    "Hook %r failed on %s; the run continues",
                    getattr(callback, "__qualname__", callback),
                    type(event).__name__,
                )

    def has_hooks(self, event_type: HookEventType | None = None) -> bool:
        """
        Check if any callbacks are registered.

        Args:
            event_type: Check for a specific type, or None to check all.

        Returns:
            True if callbacks exist, False otherwise.

        Example:
            hooks.has_hooks(AfterModelCall)  # True or False
            hooks.has_hooks()                # any hooks at all?
        """
        if event_type is None:
            return any(len(cbs) > 0 for cbs in self._hooks.values())
        return bool(self._hooks.get(event_type))

    def deregister(self, event_type: HookEventType | None = None) -> None:
        """
        Remove callbacks for one event type or all event types.

        Args:
            event_type: The type to clear, or None to clear everything.

        Example:
            hooks.deregister(AfterModelCall)  # remove only these
            hooks.deregister()                # remove everything
        """
        if event_type is None:
            self._hooks.clear()
        else:
            self._hooks.pop(event_type, None)
