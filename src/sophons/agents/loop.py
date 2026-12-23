from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
import threading
import uuid
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ValidationError

from opentelemetry import trace
from opentelemetry.trace import StatusCode

from sophons.agents.conversation import (
    ConversationManager,
    PrepareContext,
    TokenCounter,
)
from sophons.agents.hooks import (
    AfterModelCall,
    AfterToolCall,
    AgentEnded,
    AgentFailed,
    AgentFinished,
    AgentStarted,
    BeforeModelCall,
    BeforeToolCall,
    HookRegistry,
    MessageAdded,
    ModelStreamed,
)
from sophons.agents.responses import (
    AgentMetrics,
    AgentResult,
    StopReason,
    ToolResult,
    ToolUse,
)
from sophons.agents.retry import RetryStrategy, no_retry
from sophons.agents.state import RunLimits, RunState
from sophons.agents.control import RunControl, RunStopped, call_callable
from sophons.errors import is_context_overflow
from sophons.guardrails import GuardrailChain, GuardrailContext
from sophons.guardrails.approval import ApprovalRequest, Approver
from sophons.models.chat import AsyncChatModel, ChatModel
from sophons.models.messages import Message
from sophons.models.streaming import MessageComplete, process_stream, stream_model
from sophons.agents.streaming import emit as emit_stream_event, is_streaming
from sophons.observability import _semconv
from sophons.tools.base import AsyncTool, Tool
from sophons.tools.validation import validate_tool_args
from sophons.agents.output import OutputTool, format_validation_error


logger = logging.getLogger(__name__)

_TRACER = trace.get_tracer("sophons.agents")


# ---------------------------------------------------------------------------
# AgentLoop
# ---------------------------------------------------------------------------


class AgentLoop:
    """
    Drives a single agent run from first user message to final answer.

    The loop is intentionally thin:

    - It prepares context, calls the model, executes tools, and tracks state.
    - All side effects (logging, tracing, session saving) happen via hooks.
    - Retry logic is delegated to RetryStrategy.
    - Context window management is delegated to ConversationManager.

    Usage::

        loop = AgentLoop(
            model=my_model,
            tools=[search, calculator],
            hooks=registry,
            conversation_manager=manager,
            retry_strategy=exponential_backoff(),
            limits=RunLimits(max_steps=10),
        )

        result = await loop.run("What is the capital of France?")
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
        retry_strategy: RetryStrategy | None = None,
        limits: RunLimits | None = None,
        guardrails: GuardrailChain | None = None,
        approver: Approver | None = None,
    ) -> None:
        self._model = model
        self._tools: dict[str, Tool | AsyncTool] = {t.name: t for t in (tools or [])}
        self._system_prompt = system_prompt
        self._hooks = hooks or HookRegistry()
        self._conversation_manager = conversation_manager
        self._token_counter = token_counter
        self._retry_strategy = retry_strategy or no_retry()
        self._limits = limits or RunLimits()
        self._guardrails = guardrails
        self._approver = approver
        self._output_tool: OutputTool | None = None

        if output_type is not None:
            self._output_tool = OutputTool(output_type)
            self._tools[self._output_tool.name] = self._output_tool



    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    async def run(
        self, input: str, *, session_id: str | None = None,
        messages: list[Message] | None = None,
        cancel_signal: threading.Event | None = None,
        notify_finished: bool = True,
        on_cancel: Callable[[AgentResult], None] | None = None,
    ) -> AgentResult:
        """Run one invocation under a shared deadline and caller-owned cancellation.

        With ``notify_finished`` (the default for a standalone loop) the loop fires the
        end-of-run events itself: ``AgentFinished`` on success and ``AgentEnded`` for
        every outcome. ``Agent`` turns this off and fires them after saving history.
        ``on_cancel`` receives the partial result (usage so far) when the run is
        cancelled, just before the ``CancelledError`` propagates.
        """
        state = RunState()
        control = RunControl(state, self._limits, cancel_signal)
        tool_uses: list[ToolUse] = []
        tool_results: list[ToolResult] = []
        attributes = {_semconv.SESSION_ID: session_id} if session_id is not None else {}
        with _TRACER.start_as_current_span("invoke_agent", attributes=attributes) as span:
            try:
                result = await control.wait(lambda: self._run(
                    input, session_id=session_id, messages=messages, state=state,
                    control=control, root_span=span,
                    tool_uses=tool_uses, tool_results=tool_results,
                ))
            except RunStopped as stopped:
                result = self._build_result(
                    stop_reason=stopped.reason, message=str(stopped), state=state,
                    tool_uses=tool_uses, tool_results=tool_results,
                    success=False, session_id=session_id,
                )
                _record_result(span, result)
            except asyncio.CancelledError:
                result = self._build_result(
                    stop_reason=StopReason.CANCELLED, message="Run cancelled", state=state,
                    tool_uses=tool_uses, tool_results=tool_results,
                    success=False, session_id=session_id,
                )
                _record_result(span, result)
                if on_cancel is not None:
                    on_cancel(result)
                if notify_finished:
                    self._hooks.invoke(AgentEnded(result=result, session_id=session_id))
                raise  # Preserve asyncio task cancellation for the caller.
            if notify_finished:
                if result.success:
                    self._hooks.invoke(AgentFinished(result=result, session_id=session_id))
                self._hooks.invoke(AgentEnded(result=result, session_id=session_id))
            return result

    async def _run(
        self, input: str, *, session_id: str | None, messages: list[Message] | None,
        state: RunState, control: RunControl, root_span: trace.Span,
        tool_uses: list[ToolUse], tool_results: list[ToolResult],
    ) -> AgentResult:
        history: list[Message] = list(messages or [])

        # Prepend system prompt if provided and not already present
        if self._system_prompt and not any(m.role == "system" for m in history):
            history.insert(0, Message(role="system", content=self._system_prompt))

        # Append the user message
        user_message = Message(role="user", content=input, id=str(uuid.uuid4()))
        history.append(user_message)
        self._hooks.invoke(MessageAdded(message=user_message, step=state.step_count))
        self._hooks.invoke(AgentStarted(input=input, session_id=session_id))

        try:
            # ── 0. Input guardrails ────────────────────────────────
            if self._guardrails is not None:
                decision = await self._guardrails.check(
                    input,
                    context=GuardrailContext(
                        boundary="input", session_id=session_id
                    ),
                )
                if not decision.allowed:
                    result = self._build_result(
                        stop_reason=StopReason.GUARDRAIL,
                        message=decision.message
                        or "This request was blocked by a guardrail.",
                        state=state,
                        tool_uses=tool_uses,
                        tool_results=tool_results,
                        success=False,
                        session_id=session_id,
                    )
                    _record_result(root_span, result)
                    return result
                if decision.action == "transform":
                    history[-1] = Message(
                        role="user",
                        content=str(decision.transformed),
                        id=user_message.id,
                    )

            while True:
                # ── 1. Check limits ────────────────────────────────────
                exceeded = state.exceeds(self._limits)
                if exceeded is not None:
                    stop_reason = _limit_to_stop_reason(exceeded)
                    result = self._build_result(
                        stop_reason=stop_reason,
                        message="",
                        state=state,
                        tool_uses=tool_uses,
                        tool_results=tool_results,
                        success=False,
                        session_id=session_id,
                    )
                    _record_result(root_span, result)
                    return result

                # ── 2. Prepare context ─────────────────────────────────
                prepare_context = PrepareContext(
                    current_input=input,
                    token_counter=self._token_counter,
                    # Models declare their window if they know it; None
                    # leaves ratio-based strategies to fall back on
                    # absolute triggers.
                    context_window=getattr(self._model, "context_window", None),
                )
                if self._conversation_manager is not None:
                    context = await call_callable(self._conversation_manager.prepare,
                        history, prepare_context)
                else:
                    context = list(history)

                # ── 3. Call model ──────────────────────────────────────
                self._hooks.invoke(
                    BeforeModelCall(messages=context, step=state.step_count)
                )

                model_call_start = time.monotonic()
                with _TRACER.start_as_current_span(
                    "chat", attributes={_semconv.STEP: state.step_count}
                ) as model_span:
                    try:
                        response: Message = await self._retry_strategy.execute(
                            lambda: self._invoke_model_attempt(context, control),
                            before_sleep=control.before_retry_sleep,
                        )
                    except Exception as model_error:
                        # A rejected-as-too-large request is recoverable in
                        # a way most provider errors are not: ask the
                        # manager for less and try once more. Estimating
                        # size beforehand can be wrong; this path does not
                        # depend on estimating correctly.
                        if (
                            self._conversation_manager is None
                            or not is_context_overflow(model_error)
                        ):
                            raise
                        logger.info(
                            "step=%s context overflow, reducing and retrying: %r",
                            state.step_count,
                            model_error,
                        )
                        model_span.add_event(
                            "context_overflow",
                            {"sophons.context.messages_before": len(context)},
                        )
                        context = await call_callable(self._conversation_manager.reduce_context,
                            history, prepare_context, model_error)
                        response = await self._retry_strategy.execute(
                            lambda: self._invoke_model_attempt(context, control),
                            before_sleep=control.before_retry_sleep,
                        )
                    _record_usage(model_span, response)
                model_call_ms = (time.monotonic() - model_call_start) * 1000

                state.input_tokens += _extract_tokens(response, "input_tokens")
                state.output_tokens += _extract_tokens(response, "output_tokens")
                state.cache_read_tokens += _extract_tokens(response, "cache_read_tokens")
                state.cache_write_tokens += _extract_tokens(response, "cache_write_tokens")

                self._hooks.invoke(
                    AfterModelCall(
                        message=response,
                        step=state.step_count,
                        duration_ms=model_call_ms,
                    )
                )

                history.append(response)
                self._hooks.invoke(
                    MessageAdded(message=response, step=state.step_count)
                )

                # ── 4. Handle tool calls ───────────────────────────────
                pending_tool_uses = _extract_tool_uses(response)

                if pending_tool_uses:
                    # ── 4a. Structured output ──────────────────────────
                    # A call to the output tool is not a request to *do*
                    # anything — it is the model handing back the answer
                    # in the required shape, so it ends the run.
                    if self._output_tool is not None:
                        final_use = next(
                            (
                                use
                                for use in pending_tool_uses
                                if use.name == self._output_tool.name
                            ),
                            None,
                        )
                        if final_use is not None:
                            if not state.reserve_tool_call(self._limits):
                                return self._finish_tool_budget(
                                    pending=pending_tool_uses, history=history,
                                    state=state, tool_uses=tool_uses,
                                    tool_results=tool_results, session_id=session_id,
                                    span=root_span,
                                )
                            tool_uses.append(final_use)

                            try:
                                output = self._output_tool.validate(
                                    final_use.input
                                )
                            except ValidationError as validation_error:
                                # Hand the model its own validation errors
                                # so it can correct them, rather than
                                # failing the run. Bounded by max_steps.
                                retry = ToolResult(
                                    tool_use_id=final_use.tool_use_id,
                                    status="error",
                                    content=format_validation_error(
                                        validation_error
                                    ),
                                )
                                tool_results.append(retry)
                                history.append(_tool_result_to_message(retry))
                                state.step_count += 1
                                continue

                            # Structured output is still final output: schema
                            # validity never bypasses the output-policy boundary.
                            state.step_count += 1
                            if self._guardrails is not None:
                                decision = await self._guardrails.check(
                                    output.model_dump_json(),
                                    context=GuardrailContext(
                                        boundary="output", session_id=session_id
                                    ),
                                )
                                rejected_message = None
                                if not decision.allowed:
                                    rejected_message = (
                                        decision.message
                                        or "The response was blocked by a guardrail."
                                    )
                                elif decision.action == "transform":
                                    try:
                                        output = self._output_tool.validate_transformed(
                                            decision.transformed
                                        )
                                    except (ValidationError, ValueError, TypeError):
                                        # Never accept an invalid transformed record
                                        # or send rejected values back to the model.
                                        rejected_message = (
                                            "The guardrail-transformed response did not "
                                            "match the required output schema."
                                        )
                                if rejected_message is not None:
                                    result = self._build_result(
                                        stop_reason=StopReason.GUARDRAIL,
                                        message=rejected_message,
                                        state=state,
                                        tool_uses=tool_uses,
                                        tool_results=tool_results,
                                        success=False,
                                        session_id=session_id,
                                    )
                                    _record_result(root_span, result)
                                    return result

                            accepted = ToolResult(
                                tool_use_id=final_use.tool_use_id,
                                status="success",
                                content=output.model_dump_json(),
                            )
                            tool_results.append(accepted)

                            result = self._build_result(
                                stop_reason=StopReason.END_TURN,
                                message=output.model_dump_json(),
                                state=state,
                                tool_uses=tool_uses,
                                tool_results=tool_results,
                                success=True,
                                session_id=session_id,
                                output=output,
                            )
                            _record_result(root_span, result)
                            return result

                    for position, tool_use in enumerate(pending_tool_uses):
                        if not state.reserve_tool_call(self._limits):
                            return self._finish_tool_budget(
                                pending=pending_tool_uses[position:], history=history,
                                state=state, tool_uses=tool_uses,
                                tool_results=tool_results, session_id=session_id,
                                span=root_span,
                            )
                        tool_result = await self._execute_tool(
                            tool_use=tool_use,
                            step=state.step_count,
                            state=state,
                        )
                        tool_uses.append(tool_use)
                        tool_results.append(tool_result)

                        result_message = _tool_result_to_message(tool_result)
                        history.append(result_message)
                        self._hooks.invoke(
                            MessageAdded(
                                message=result_message, step=state.step_count
                            )
                        )

                    state.step_count += 1
                    continue

                # ── 5. Final answer ────────────────────────────────────
                state.step_count += 1
                final_message = response.content
                if self._guardrails is not None:
                    decision = await self._guardrails.check(
                        final_message,
                        context=GuardrailContext(
                            boundary="output", session_id=session_id
                        ),
                    )
                    if not decision.allowed:
                        result = self._build_result(
                            stop_reason=StopReason.GUARDRAIL,
                            message=decision.message
                            or "The response was blocked by a guardrail.",
                            state=state,
                            tool_uses=tool_uses,
                            tool_results=tool_results,
                            success=False,
                            session_id=session_id,
                        )
                        _record_result(root_span, result)
                        return result
                    if decision.action == "transform":
                        final_message = str(decision.transformed)
                result = self._build_result(
                    stop_reason=StopReason.END_TURN,
                    message=final_message,
                    state=state,
                    tool_uses=tool_uses,
                    tool_results=tool_results,
                    success=True,
                    session_id=session_id,
                )
                _record_result(root_span, result)
                return result

        except RunStopped:
            raise
        except Exception as error:
            state.step_count += 1
            root_span.record_exception(error)
            root_span.set_status(StatusCode.ERROR, str(error))
            self._hooks.invoke(
                AgentFailed(
                    error=error, step=state.step_count, session_id=session_id
                )
            )
            result = self._build_result(
                stop_reason=StopReason.ERROR,
                message=str(error),
                state=state,
                tool_uses=tool_uses,
                tool_results=tool_results,
                success=False,
                error=error,
                session_id=session_id,
            )
            _record_result(root_span, result)
            return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _finish_tool_budget(
        self, *, pending: list[ToolUse], history: list[Message], state: RunState,
        tool_uses: list[ToolUse], tool_results: list[ToolResult],
        session_id: str | None, span: trace.Span,
    ) -> AgentResult:
        """Record skipped requests without invoking their functions or tool hooks."""
        for use in pending:
            skipped = ToolResult(
                tool_use_id=use.tool_use_id, status="error",
                content="Tool call skipped: the run's tool-call budget is exhausted.",
            )
            tool_uses.append(use)
            tool_results.append(skipped)
            message = _tool_result_to_message(skipped)
            history.append(message)
            self._hooks.invoke(MessageAdded(message=message, step=state.step_count))
        state.step_count += 1
        result = self._build_result(
            stop_reason=StopReason.MAX_TOOL_CALLS,
            message="The run stopped because its tool-call budget was exhausted.",
            state=state, tool_uses=tool_uses, tool_results=tool_results,
            success=False, session_id=session_id,
        )
        _record_result(span, result)
        return result

    async def _invoke_model_attempt(self, messages: list[Message], control: RunControl) -> Message:
        control.reserve_model_attempt()
        response = await self._invoke_model(messages, control)
        control.check()  # A late result cannot be accepted or used for more work.
        return response

    def _consume_stream(self, messages: list[Message], step: int,
                        cancel_signal: threading.Event | None) -> Message:
        """Read a streamed model response, publishing each event as it arrives."""
        final = None
        events = stream_model(self._model, messages, tools=list(self._tools.values()))
        for event in process_stream(events, cancel_signal=cancel_signal):
            if isinstance(event, MessageComplete):
                final = event
                continue
            emit_stream_event(event)
            self._hooks.invoke(ModelStreamed(event=event, step=step))
        if final is None:  # process_stream always ends with a completion
            raise TypeError("Model stream ended without a completed message.")
        return final.message

    async def _invoke_model(self, messages: list[Message], control: RunControl | None = None) -> Message:
        """Call the model, supporting both sync and async ChatModel.

        The response is streamed only while something is listening: an
        ``Agent.stream()`` consumer or a ``ModelStreamed`` hook. Otherwise the
        call is exactly the non-streaming ``invoke`` it has always been.
        """
        listening = is_streaming() or self._hooks.has_hooks(ModelStreamed)
        if listening and not inspect.iscoroutinefunction(getattr(self._model, "invoke", None)):
            step = control.state.step_count if control is not None else 0
            signal = control.cancel_signal if control is not None else None
            return await call_callable(self._consume_stream, messages, step, signal)
        if hasattr(self._model, "invoke"):
            return await call_callable(self._model.invoke, messages, tools=list(self._tools.values()))
        raise TypeError(
            f"Model {type(self._model).__name__!r} does not implement invoke()."
        )

    async def _execute_tool(
        self,
        *,
        tool_use: ToolUse,
        step: int,
        state: RunState,
    ) -> ToolResult:
        """Look up and execute a tool, returning a ToolResult."""
        started = BeforeToolCall(tool_use=tool_use, step=step)
        emit_stream_event(started)
        self._hooks.invoke(started)

        tool_call_start = time.monotonic()

        tool = self._tools.get(tool_use.name)

        with _TRACER.start_as_current_span(
            f"execute_tool {tool_use.name}",
            attributes={
                _semconv.TOOL_NAME: tool_use.name,
                _semconv.TOOL_CALL_ID: tool_use.tool_use_id,
                _semconv.STEP: step,
            },
        ) as tool_span:
            tool_args = tool_use.input
            blocked = None
            denial_content: str | None = None
            if tool is not None and self._guardrails is not None:
                decision = await self._guardrails.check(
                    tool_args,
                    context=GuardrailContext(
                        boundary="tool", tool_name=tool_use.name
                    ),
                )
                if decision.action == "confirm":
                    if self._approver is None:
                        blocked = decision
                        denial_content = (
                            "Tool call requires approval but no approver is "
                            f"configured: {decision.reason}"
                        )
                    else:
                        approval_start = time.monotonic()
                        approval = await self._approver.approve(
                            ApprovalRequest(
                                boundary="tool",
                                reason=decision.reason,
                                value=tool_args,
                                tool_name=tool_use.name,
                            )
                        )
                        tool_span.add_event(
                            "approval",
                            {
                                "sophons.approval.approved": approval.approved,
                                "sophons.approval.approver": approval.approver,
                                "sophons.approval.wait_ms": (
                                    time.monotonic() - approval_start
                                )
                                * 1000,
                            },
                        )
                        if not approval.approved:
                            blocked = decision
                            denial_content = (
                                f"Tool call denied by {approval.approver}"
                                + (f": {approval.note}" if approval.note else "")
                            )
                elif not decision.allowed:
                    blocked = decision
                elif decision.action == "transform" and isinstance(
                    decision.transformed, dict
                ):
                    # transformed is Any | None; at the tool boundary only a
                    # dict of arguments is usable, so ignore anything else
                    # rather than handing tool.call() a non-mapping.
                    tool_args = decision.transformed

            if tool is None:
                tool_result = ToolResult(
                    tool_use_id=tool_use.tool_use_id,
                    status="error",
                    content=f"Tool {tool_use.name!r} is not registered.",
                )
            elif blocked is not None:
                tool_result = ToolResult(
                    tool_use_id=tool_use.tool_use_id,
                    status="error",
                    content=denial_content
                    or f"Tool call blocked by guardrail: {blocked.reason}",
                )
            elif problems := validate_tool_args(
                tool_args, getattr(tool, "args_schema", None)
            ):
                # Checked after guardrails so the arguments the tool would
                # receive are the ones validated. The message names fields
                # and types only, so the model can correct its call.
                tool_result = ToolResult(
                    tool_use_id=tool_use.tool_use_id,
                    status="error",
                    content=f"Invalid arguments for tool {tool_use.name!r}: "
                    + "; ".join(problems),
                )
            else:
                try:
                    raw = await call_callable(tool.call, tool_args)
                    tool_result = ToolResult(
                        tool_use_id=tool_use.tool_use_id,
                        status="success",
                        content=json.dumps(raw) if not isinstance(raw, str) else raw,
                    )
                except Exception:
                    # Exception messages may contain credentials, SQL or private data.
                    # Never send them to the model, hooks, logs or span status.
                    logger.debug("tool=%s | tool execution failed", tool_use.name)
                    tool_result = ToolResult(
                        tool_use_id=tool_use.tool_use_id,
                        status="error",
                        content="Tool execution failed. The operation could not be completed.",
                    )

            if tool_result.status == "error":
                tool_span.set_status(StatusCode.ERROR, tool_result.content)

        tool_call_ms = (time.monotonic() - tool_call_start) * 1000
        state.record_tool_call(
            tool_use.name, tool_call_ms, error=tool_result.status == "error"
        )
        finished = AfterToolCall(
            tool_use=tool_use,
            tool_result=tool_result,
            step=step,
            duration_ms=tool_call_ms,
        )
        emit_stream_event(finished)
        self._hooks.invoke(finished)
        return tool_result

    def _build_result(
        self,
        *,
        stop_reason: StopReason,
        message: str,
        state: RunState,
        tool_uses: list[ToolUse],
        tool_results: list[ToolResult],
        success: bool,
        session_id: str | None = None,
        error: Exception | None = None,
        output: Any = None,
    ) -> AgentResult:
        metrics = AgentMetrics(
            steps=state.step_count,
            model_calls=state.model_call_count,
            tool_calls=state.tool_call_count,
            input_tokens=state.input_tokens,
            output_tokens=state.output_tokens,
            cache_read_tokens=state.cache_read_tokens,
            cache_write_tokens=state.cache_write_tokens,
            duration_ms=state.elapsed_seconds() * 1000,
            per_tool=state.per_tool,
        )
        return AgentResult(
            stop_reason=stop_reason,
            message=message,
            metrics=metrics,
            tool_uses=tool_uses,
            tool_results=tool_results,
            success=success,
            error=str(error) if error is not None else None,
            output=output,
        )


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _record_result(span: trace.Span, result: AgentResult) -> None:
    """Stamp run-level metrics onto the root span."""
    metrics = result.metrics
    span.set_attributes(
        {
            _semconv.STOP_REASON: result.stop_reason.value,
            _semconv.STEPS: metrics.steps,
            _semconv.MODEL_CALLS: metrics.model_calls,
            _semconv.TOOL_CALLS: metrics.tool_calls,
            _semconv.INPUT_TOKENS: metrics.input_tokens,
            _semconv.OUTPUT_TOKENS: metrics.output_tokens,
        }
    )


def _record_usage(span: trace.Span, message: Message) -> None:
    """Stamp token usage from the model response onto a chat span."""
    usage = message.metadata.get("usage", {})
    if not isinstance(usage, dict) or not usage:
        return
    span.set_attributes(
        {
            _semconv.INPUT_TOKENS: usage.get("input_tokens", 0),
            _semconv.OUTPUT_TOKENS: usage.get("output_tokens", 0),
        }
    )
    if "cache_read_tokens" in usage:
        span.set_attribute(_semconv.CACHE_READ_TOKENS, usage["cache_read_tokens"])
    if "cache_write_tokens" in usage:
        span.set_attribute(_semconv.CACHE_WRITE_TOKENS, usage["cache_write_tokens"])


def _limit_to_stop_reason(limit: str) -> StopReason:
    mapping: dict[str, StopReason] = {
        "max_steps": StopReason.MAX_STEPS,
        "max_model_calls": StopReason.MAX_MODEL_CALLS,
        "max_tool_calls": StopReason.MAX_TOOL_CALLS,
        "max_tokens": StopReason.MAX_TOKENS,
        "max_runtime": StopReason.MAX_RUNTIME,
    }
    return mapping.get(limit, StopReason.ERROR)


def _extract_tokens(message: Message, key: str) -> int:
    """Read token counts from message metadata if the model wrote them."""
    usage = message.metadata.get("usage", {})
    return int(usage.get(key, 0)) if isinstance(usage, dict) else 0


def _extract_tool_uses(message: Message) -> list[ToolUse]:
    """
    Extract tool calls from the model response.

    Models report tool calls in message.metadata["tool_calls"] as a list of
    dicts with at minimum: tool_use_id, name, input.
    """
    raw = message.metadata.get("tool_calls")
    if not raw or not isinstance(raw, list):
        return []

    uses: list[ToolUse] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        tool_use_id = item.get("tool_use_id") or item.get("id") or str(uuid.uuid4())
        name = item.get("name", "")
        input_data = item.get("input") or item.get("arguments") or {}
        if isinstance(input_data, str):
            try:
                input_data = json.loads(input_data)
            except json.JSONDecodeError:
                input_data = {"raw": input_data}
        uses.append(ToolUse(tool_use_id=tool_use_id, name=name, input=input_data))
    return uses


def _tool_result_to_message(result: ToolResult) -> Message:
    """Convert a ToolResult into a Message the model can read."""
    return Message(
        role="tool",
        content=result.content,
        id=str(uuid.uuid4()),
        metadata={
            "tool_use_id": result.tool_use_id,
            "status": result.status,
        },
    )
