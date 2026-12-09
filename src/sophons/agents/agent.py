from __future__ import annotations

import asyncio
import logging
import threading
import uuid
from collections.abc import AsyncIterator
from dataclasses import replace
from typing import Any

from pydantic import BaseModel

from sophons.agents.conversation import ConversationManager, TokenCounter
from sophons.agents.hooks import HookCallback, HookEventT, HookRegistry
from sophons.agents.loop import AgentLoop
from sophons.agents.memory import MemoryConfig
from sophons.agents.responses import AgentResult, AgentMetrics, StopReason
from sophons.errors import SessionPersistenceError
from sophons.agents.hooks import AgentEnded, AgentFailed, AgentFinished
from sophons.agents.retry import RetryStrategy, exponential_backoff
from sophons.agents.session import InMemorySessionManager, SessionManager
from sophons.agents.state import RunLimits
from sophons.agents.streaming import close_sink, open_sink
from sophons.guardrails import Guardrail, GuardrailChain
from sophons.guardrails.approval import Approver
from sophons.memory import MemoryManager
from sophons.models.chat import AsyncChatModel, ChatModel
from sophons.models.messages import Message
from sophons.tools.base import AsyncTool, Tool

logger = logging.getLogger(__name__)


class Agent:
    """
    The public entry point for running a Sophons agent.

    ``Agent`` wires together all the building blocks — model, tools, hooks,
    conversation management, session persistence, and retry — into one object
    you can call from your application.

    Minimal usage::

        agent = Agent(model=my_model)
        result = agent("What is the capital of France?")

    With everything configured::

        agent = Agent(
            model=my_model,
            tools=[search, calculator],
            system_prompt="You are a helpful assistant.",
            session_manager=FileSessionManager("./sessions"),
        )
        agent.add_hook(my_callback)
        result = agent("Hello", session_id="user-123")

    Session behaviour:
        Passing ``session_id`` to ``run()`` is what enables persistence: the
        agent loads prior conversation history before the run and saves the
        updated history afterward. Set ``persist=False`` to load history without
        saving the candidate turn or extracting long-term memory, allowing the
        application to validate and accept the result first. Without an id,
        session loading and saving are no-ops.

        ``session_manager`` decides only *where* that history lives. When it
        is omitted an ``InMemorySessionManager`` is used, so a session id on
        its own gives memory that lasts as long as the process; pass a
        ``FileSessionManager`` for history that survives a restart.

    Async usage::

        result = await agent.run("Hello")
    """

    def __init__(
        self,
        *,
        model: ChatModel | AsyncChatModel,
        tools: list[Tool | AsyncTool] | None = None,
        output_type: type[BaseModel] | None = None,
        system_prompt: str | None = None,
        hooks: HookRegistry | None = None,
        conversation_manager: ConversationManager | None = None,
        token_counter: TokenCounter | None = None,
        session_manager: SessionManager | None = None,
        retry_strategy: RetryStrategy | None = None,
        limits: RunLimits | None = None,
        guardrails: GuardrailChain | list[Guardrail] | None = None,
        approver: Approver | None = None,
        memory_manager: MemoryManager | None = None,
        memory_config: MemoryConfig | None = None,
    ) -> None:
        self._session_manager = session_manager or InMemorySessionManager()
        self._hooks = hooks or HookRegistry()
        self._memory_manager = memory_manager
        self._memory_config = self._resolve_memory_config(
            memory_manager,
            memory_config,
        )
        if isinstance(guardrails, list):
            guardrails = GuardrailChain(guardrails)
        tools = self._with_memory_tools(tools)
        self._loop = AgentLoop(
            model=model,
            tools=tools,
            output_type=output_type,
            system_prompt=system_prompt,
            hooks=self._hooks,
            conversation_manager=conversation_manager,
            token_counter=token_counter,
            retry_strategy=retry_strategy or exponential_backoff(),
            limits=limits,
            guardrails=guardrails,
            approver=approver,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(
        self,
        input: str,
        *,
        session_id: str | None = None,
        persist: bool = True,
        cancel_signal: threading.Event | None = None,
    ) -> AgentResult:
        """
        Run the agent for one user message.

        Args:
            input:      The user's message.
            session_id: When provided and a ``session_manager`` is configured,
                        conversation history is loaded before the run and saved
                        after.  Pass the same ID across calls to maintain a
                        continuous conversation.  If no ID is given a fresh
                        conversation is started each time.
            persist:    When ``False``, load existing session history but do not
                        save generated messages or run automatic long-term memory
                        extraction. Use this when the application must validate
                        and accept a result before updating durable state.

        Returns:
            ``AgentResult`` with the final message, stop reason, metrics,
            and any tool activity from this run.

        History is saved only for a successful answer or a guardrail refusal (whose
        message is meant for the user). A run that hits a limit, errors or is cancelled
        saves nothing, so error text never becomes part of the conversation. Long-term
        memory is extracted from successful runs only.

        ``AgentEnded`` fires exactly once, after saving, for every outcome; on
        cancellation it fires before the ``CancelledError`` propagates.
        """
        # The latest result known for this run, so a cancellation at any point can still
        # report the usage spent so far.
        latest: list[AgentResult] = []
        try:
            result = await self._run_once(
                input,
                session_id=session_id,
                persist=persist,
                cancel_signal=cancel_signal,
                latest=latest,
            )
        except asyncio.CancelledError:
            cancelled = _as_cancelled(latest[-1] if latest else None)
            self._hooks.invoke(AgentEnded(result=cancelled, session_id=session_id))
            raise
        self._hooks.invoke(AgentEnded(result=result, session_id=session_id))
        return result

    async def _run_once(
        self,
        input: str,
        *,
        session_id: str | None,
        persist: bool,
        cancel_signal: threading.Event | None,
        latest: list[AgentResult],
    ) -> AgentResult:
        try:
            prior_messages = await self._load_session(session_id)
        except SessionPersistenceError as error:
            return self._session_failure(error, session_id=session_id)
        namespace = self._memory_namespace(input, session_id)
        memory_context = await self._memory_context(input, namespace)
        loop_input = self._with_memory_context(input, memory_context)

        result = await self._loop.run(
            loop_input,
            session_id=session_id,
            messages=prior_messages,
            cancel_signal=cancel_signal,
            notify_finished=False,
            on_cancel=latest.append,
        )
        latest.append(result)

        if persist and _should_save(result):
            try:
                await self._save_session(session_id, prior_messages, input, result)
            except SessionPersistenceError as error:
                return self._session_failure(error, session_id=session_id, candidate=result)
            if result.success:
                await self._add_memory(input, result, namespace)
        if result.success:
            self._hooks.invoke(AgentFinished(result=result, session_id=session_id))
        return result

    async def stream(
        self,
        input: str,
        *,
        session_id: str | None = None,
        persist: bool = True,
        cancel_signal: threading.Event | None = None,
    ) -> AsyncIterator[Any]:
        """
        Run the agent and yield what happens as it happens.

        Yields, in order of occurrence:

        - model stream events (``TextDelta``, ``ToolCallDelta``, ``UsageUpdate``,
          ``MessageStop`` and so on) for every model call in the run,
        - ``BeforeToolCall`` and ``AfterToolCall`` around each tool execution,
        - finally the ``AgentResult``, the same object ``run`` returns.

        Budgets, deadlines, guardrails and session handling are those of
        ``run``. Streamed text has not been through output validation: treat it
        as provisional until the final result arrives. A model without native
        streaming yields each response as a single delta.

        Stopping iteration early cancels the run.
        """
        queue: asyncio.Queue = asyncio.Queue()
        token = open_sink(queue)
        try:
            # The task copies the current context, so it and the threads it starts
            # publish to this queue and to no other stream's.
            task = asyncio.ensure_future(
                self.run(
                    input,
                    session_id=session_id,
                    persist=persist,
                    cancel_signal=cancel_signal,
                )
            )
        finally:
            close_sink(token)
        try:
            while True:
                waiter = asyncio.ensure_future(queue.get())
                done, _ = await asyncio.wait({waiter, task}, return_when=asyncio.FIRST_COMPLETED)
                if waiter in done:
                    yield waiter.result()
                    continue
                waiter.cancel()
                break
            result = await task
            while not queue.empty():  # events published just before the run ended
                yield queue.get_nowait()
            yield result
        finally:
            if not task.done():
                task.cancel()

    def run_sync(
        self,
        input: str,
        *,
        session_id: str | None = None,
        persist: bool = True,
        cancel_signal: threading.Event | None = None,
    ) -> AgentResult:
        """
        Synchronous wrapper around ``run()``.

        Useful for scripts, REPLs, and tests that are not running inside an
        async event loop.  Cannot be called from inside a running event loop —
        use ``await agent.run()`` there instead.

        Raises:
            RuntimeError: If called from inside a running event loop.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop is not None:
            raise RuntimeError(
                "Agent.run_sync() cannot be called from inside a running event loop. "
                "Use 'await agent.run()' instead."
            )

        return asyncio.run(
            self.run(
                input,
                session_id=session_id,
                persist=persist,
                cancel_signal=cancel_signal,
            )
        )

    def new_session_id(self) -> str:
        """Generate a fresh unique session ID."""
        return str(uuid.uuid4())

    def __call__(
        self,
        input: str,
        *,
        session_id: str | None = None,
        persist: bool = True,
        cancel_signal: threading.Event | None = None,
    ) -> AgentResult:
        """Shorthand for run_sync — lets you call the agent like a function."""
        return self.run_sync(
            input,
            session_id=session_id,
            persist=persist,
            cancel_signal=cancel_signal,
        )

    def add_hook(self, callback: HookCallback[HookEventT]) -> None:
        """Register a lifecycle hook by inferring its event annotation."""
        self._hooks.add(callback)

    # ------------------------------------------------------------------
    # Memory helpers
    # ------------------------------------------------------------------

    def _resolve_memory_config(
        self,
        memory_manager: MemoryManager | None,
        memory_config: MemoryConfig | None,
    ) -> MemoryConfig:
        if memory_config is not None:
            return memory_config
        if memory_manager is not None:
            return MemoryConfig(**memory_manager.agent_config())
        return MemoryConfig()

    def _with_memory_tools(
        self, tools: list[Tool | AsyncTool] | None
    ) -> list[Tool | AsyncTool] | None:
        if self._memory_manager is None:
            return tools
        if not (
            self._memory_config.add_search_tool
            or self._memory_config.add_write_tool
        ):
            return tools

        from sophons.tools.memory import AddMemoryTool, SearchMemoryTool

        configured = list(tools or [])
        namespace = self._memory_config.namespace
        if namespace is None:
            # Dynamic namespaces are resolved per run for automatic injection and
            # extraction. Tools need a stable scope because model calls do not
            # pass session metadata into tool arguments.
            return configured
        if self._memory_config.add_search_tool:
            configured.append(SearchMemoryTool(self._memory_manager, namespace))
        if self._memory_config.add_write_tool:
            configured.append(AddMemoryTool(self._memory_manager, namespace))
        return configured

    def _memory_namespace(
        self, input: str, session_id: str | None
    ) -> tuple[str, ...] | None:
        if self._memory_manager is None:
            return None
        return self._memory_config.resolve_namespace(input, session_id)

    async def _memory_context(
        self,
        input: str,
        namespace: tuple[str, ...] | None,
    ) -> str:
        if (
            self._memory_manager is None
            or namespace is None
            or not self._memory_config.inject
        ):
            return ""
        return await self._memory_manager.format_context(
            query=input,
            namespace=namespace,
            limit=self._memory_config.inject_limit,
        )

    def _with_memory_context(self, input: str, memory_context: str) -> str:
        if not memory_context:
            return input
        return (
            f"{self._memory_config.context_header}\n"
            f"{memory_context}\n\n"
            f"Current user message:\n{input}"
        )

    async def _add_memory(
        self,
        user_input: str,
        result: AgentResult,
        namespace: tuple[str, ...] | None,
    ) -> None:
        if (
            self._memory_manager is None
            or namespace is None
            or not self._memory_config.extract_after_run
        ):
            return
        messages = [Message(role="user", content=user_input)]
        if result.message:
            messages.append(Message(role="assistant", content=result.message))
        await self._memory_manager.add(messages=messages, namespace=namespace)

    # ------------------------------------------------------------------
    # Session helpers
    # ------------------------------------------------------------------

    async def _load_session(self, session_id: str | None) -> list:
        # The session id is what enables persistence, not the manager —
        # __init__ substitutes an InMemorySessionManager when none is given,
        # so there is always somewhere to write. Without an id there is no key
        # to file history under, and both load and save become no-ops.
        if session_id is None:
            return []
        try:
            messages = await self._session_manager.load(session_id)
            if not isinstance(messages, list) or any(
                not isinstance(message, Message)
                or message.role not in {"system", "user", "assistant", "tool"}
                or not isinstance(message.content, str)
                or not isinstance(message.metadata, dict)
                for message in messages
            ):
                raise SessionPersistenceError("load")
            logger.debug(
                "session=%s loaded %d prior messages", session_id, len(messages)
            )
            return messages
        except Exception as exc:
            logger.warning("Session history load failed; returning a persistence error")
            if isinstance(exc, SessionPersistenceError):
                raise
            raise SessionPersistenceError("load") from exc


    async def _save_session(
        self,
        session_id: str | None,
        prior_messages: list,
        user_input: str,
        result: AgentResult,
    ) -> None:
        if session_id is None:
            return

        from sophons.models.messages import Message

        updated = list(prior_messages)
        user_message = Message(role="user", content=user_input)
        updated.append(user_message)
        has_reply = bool(result.message)
        if has_reply:
            updated.append(Message(role="assistant", content=result.message))
        updated = _ensure_message_ids(updated)

        try:
            await self._session_manager.save(session_id, updated)
            logger.debug(
                "session=%s saved %d messages", session_id, len(updated)
            )
        except Exception as exc:
            logger.warning("Session history save failed; returning a persistence error")
            if isinstance(exc, SessionPersistenceError):
                raise
            raise SessionPersistenceError("save") from exc
        if has_reply:
            result.user_message_id, result.assistant_message_id = updated[-2].id, updated[-1].id
        else:
            result.user_message_id = updated[-1].id

    def _session_failure(self, error: SessionPersistenceError, *,
                         session_id: str | None, candidate: AgentResult | None = None) -> AgentResult:
        result = AgentResult(
            stop_reason=StopReason.SESSION_ERROR, message=str(error),
            metrics=candidate.metrics if candidate is not None else AgentMetrics(),
            tool_uses=candidate.tool_uses if candidate is not None else [],
            tool_results=candidate.tool_results if candidate is not None else [],
            success=False, error=str(error), output=None,
        )
        self._hooks.invoke(AgentFailed(error=error, step=result.metrics.steps, session_id=session_id))
        return result


def _should_save(result: AgentResult) -> bool:
    """Save a real answer or a guardrail refusal; never limit, error or cancel text."""
    return result.success or result.stop_reason == StopReason.GUARDRAIL


def _as_cancelled(result: AgentResult | None) -> AgentResult:
    """The result to report for a cancelled run, keeping any usage already spent."""
    if result is None:
        return AgentResult(
            stop_reason=StopReason.CANCELLED, message="Run cancelled", metrics=AgentMetrics(),
            tool_uses=[], tool_results=[], success=False,
        )
    if result.stop_reason == StopReason.CANCELLED:
        return result
    return replace(
        result, stop_reason=StopReason.CANCELLED, message="Run cancelled", success=False,
        output=None,
    )


def _ensure_message_ids(messages: list) -> list:
    """
    Give every message a stable id before the history becomes durable.

    Ids are assigned at the persistence boundary rather than by each producer:
    model adapters return messages without one, and the loop's own ids do not
    reach this point because ``AgentResult`` carries the final text rather than
    the message objects.

    Without this, stored messages are anonymous — they cannot be joined to a
    trace span, addressed for edit or delete, or de-duplicated on reload, and a
    replay would invent a different identity each time. Existing ids are left
    alone, so they survive the round trip through ``from_dict`` and stay stable
    across reloads; messages saved before this existed are healed on next write.
    """
    return [
        message if message.id else message.with_id(str(uuid.uuid4()))
        for message in messages
    ]
