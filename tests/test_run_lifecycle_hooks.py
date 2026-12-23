"""Run lifecycle: one AgentEnded per run, safe hooks, honest history and saved ids."""

import asyncio
import logging

import pytest

from sophons.agents import (
    Agent,
    AgentEnded,
    AgentFinished,
    AgentLoop,
    HookRegistry,
    InMemorySessionManager,
    RunLimits,
    StopReason,
)
from sophons.guardrails import PatternGuardrail
from sophons.models import Message

USAGE = {"usage": {"input_tokens": 100, "output_tokens": 20}}


class Answering:
    def __init__(self, text="Dry the maize before storing it."):
        self.text = text

    def invoke(self, messages, tools=None):
        return Message(role="assistant", content=self.text, metadata=USAGE)


class Failing:
    def invoke(self, messages, tools=None):
        raise RuntimeError("provider exploded")


class Slow:
    def __init__(self, seconds):
        self.seconds = seconds

    async def invoke(self, messages, tools=None):
        await asyncio.sleep(self.seconds)
        return Message(role="assistant", content="Too late", metadata=USAGE)


def ended_events(agent: Agent) -> list[AgentEnded]:
    events: list[AgentEnded] = []
    agent.add_hook(collect_into(events))
    return events


def collect_into(events):
    def on_ended(event: AgentEnded) -> None:
        events.append(event)

    return on_ended


# ── AgentEnded fires once for every outcome ───────────────────────────────────


@pytest.mark.asyncio
async def test_a_successful_run_ends_once_after_history_is_saved():
    sessions = InMemorySessionManager()
    agent = Agent(model=Answering(), session_manager=sessions)
    events = ended_events(agent)

    result = await agent.run("How do I store maize?", session_id="s1")

    [event] = events
    assert event.result is result and event.session_id == "s1"
    assert result.success and result.metrics.input_tokens == 100
    user, assistant = await sessions.load("s1")
    assert (result.user_message_id, result.assistant_message_id) == (user.id, assistant.id)


@pytest.mark.asyncio
async def test_a_failed_run_ends_once_and_saves_no_error_text():
    sessions = InMemorySessionManager()
    agent = Agent(model=Failing(), session_manager=sessions)
    events = ended_events(agent)

    result = await agent.run("How do I store maize?", session_id="s1")

    [event] = events
    assert event.result.stop_reason == StopReason.ERROR and not event.result.success
    assert await sessions.load("s1") == []
    assert (result.user_message_id, result.assistant_message_id) == (None, None)


@pytest.mark.asyncio
async def test_a_run_that_hits_a_limit_ends_once_and_saves_nothing():
    sessions = InMemorySessionManager()
    agent = Agent(
        model=Slow(1), session_manager=sessions, limits=RunLimits(max_runtime_seconds=0.03)
    )
    events = ended_events(agent)

    await agent.run("How do I store maize?", session_id="s1")

    [event] = events
    assert event.result.stop_reason == StopReason.MAX_RUNTIME
    assert await sessions.load("s1") == []


@pytest.mark.asyncio
async def test_a_guardrail_refusal_ends_once_and_is_saved_for_the_user():
    sessions = InMemorySessionManager()
    blocker = PatternGuardrail(
        patterns={"poem": r"poem"}, action="block", boundaries=("input",),
        message="I can only help with farming.",
    )
    agent = Agent(model=Answering(), session_manager=sessions, guardrails=[blocker])
    events = ended_events(agent)

    result = await agent.run("Write me a poem", session_id="s1")

    [event] = events
    assert event.result.stop_reason == StopReason.GUARDRAIL
    user, refusal = await sessions.load("s1")
    assert refusal.content == "I can only help with farming."
    assert (result.user_message_id, result.assistant_message_id) == (user.id, refusal.id)


@pytest.mark.asyncio
async def test_a_cancelled_run_ends_once_before_the_cancellation_propagates():
    sessions = InMemorySessionManager()
    agent = Agent(model=Slow(5), session_manager=sessions)
    events = ended_events(agent)

    task = asyncio.ensure_future(agent.run("How do I store maize?", session_id="s1"))
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    [event] = events
    assert event.result.stop_reason == StopReason.CANCELLED and not event.result.success
    assert await sessions.load("s1") == []


@pytest.mark.asyncio
async def test_a_stream_ends_once():
    agent = Agent(model=Answering())
    events = ended_events(agent)

    items = [item async for item in agent.stream("How do I store maize?")]

    [event] = events
    assert event.result is items[-1]


@pytest.mark.asyncio
async def test_a_standalone_loop_ends_once_and_finishes_on_success():
    hooks = HookRegistry()
    seen = []
    hooks.register([AgentEnded, AgentFinished], lambda event: seen.append(type(event)))

    await AgentLoop(model=Answering(), hooks=hooks).run("How do I store maize?")

    assert seen == [AgentFinished, AgentEnded]


# ── hooks are safe to register ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_crashing_hook_is_logged_and_never_breaks_the_run(caplog):
    hooks = HookRegistry()
    calls = []

    def broken(event: AgentEnded) -> None:
        raise ValueError("bug in an observer")

    hooks.add(broken)
    hooks.register(AgentEnded, calls.append)

    with caplog.at_level(logging.ERROR, logger="sophons.agents.hooks"):
        result = await Agent(model=Answering(), hooks=hooks).run("How do I store maize?")

    assert result.success
    assert len(calls) == 1  # later hooks still run
    assert "bug in an observer" in caplog.text


def test_hook_errors_can_be_raised_in_tests():
    hooks = HookRegistry(raise_errors=True)

    def broken(event: AgentEnded) -> None:
        raise ValueError("boom")

    hooks.add(broken)
    with pytest.raises(ValueError, match="boom"):
        hooks.invoke(AgentEnded(result=None))  # type: ignore[arg-type]


def test_async_hooks_are_refused_instead_of_never_running():
    async def on_ended(event: AgentEnded) -> None:
        pass

    with pytest.raises(TypeError, match="plain functions"):
        HookRegistry().add(on_ended)
