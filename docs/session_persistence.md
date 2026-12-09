# Session persistence outcomes

Session storage is explicit: `load` returns an empty list only for a genuinely
missing session. Corrupt records, unreadable files and repository failures raise
`SessionPersistenceError` with a safe operation message. The original error is
chained for controlled developer diagnostics, not printed in SDK logs/results.

```python
from sophons.agents import Agent, StopReason

result = await agent.run("Continue the conversation", session_id="owned-session")
if result.stop_reason == StopReason.SESSION_ERROR:
    # Treat the turn as failed; don't display it as a saved successful answer.
    print(result.message)
```

If loading fails, Agent stops before model work. If saving fails, it returns
`success=False`, `stop_reason=session_error`, a safe error message, and no final
typed output. Completed work metrics and tool diagnostics are retained. The
SDK does not regenerate the answer automatically. A save failure does not undo
tools already executed; applications need idempotency before retrying a turn.

`AgentFinished` fires only after successful session saving and post-run memory
work. A persistence error instead emits `AgentFailed` carrying a safe
`SessionPersistenceError`. Direct `AgentLoop` calls still signal completion of
their own loop; that is not proof that application storage committed a result.

## What a turn saves

History is saved only for a successful answer or a guardrail refusal, whose
message is written for the user. A run that hits a limit (steps, model or tool
calls, tokens, time), fails or is cancelled saves nothing: neither the user's
message nor error text, so a failure never appears in the conversation as if
the assistant had said it, and the client can retry the turn. Long-term memory
is extracted from successful runs only.

When a turn is saved, `result.user_message_id` and `result.assistant_message_id`
name the stored messages, so feedback or audit records can point at them. Both
are `None` when nothing was saved.

## Observing every run

`AgentEnded` fires exactly once per run, whatever the outcome: success,
guardrail, limit, error, session error or cancellation. It fires after saving,
so its `result` carries the saved message ids; on cancellation it fires before
the `CancelledError` reaches the caller, with `stop_reason=cancelled` and the
usage recorded so far. Use it for per-run records such as cost and latency.

```python
from sophons.agents import AgentEnded

def record(event: AgentEnded) -> None:
    r = event.result
    print(r.stop_reason, r.metrics.input_tokens, r.assistant_message_id)

agent.add_hook(record)
```

Hook callbacks are plain functions called inline. Schedule slow or async work
(a database write) from the callback instead of doing it there. A callback that
raises is logged and skipped, so an observer can never break a run; build the
registry with `HookRegistry(raise_errors=True)` to surface those errors in tests.

`FileSessionManager` serializes to a private temporary file in the same
directory, flushes/fsyncs that file and atomically replaces the session JSON.
Failure before replacement preserves the previous history. Temporary files
are cleaned up; corruption is never overwritten by silently starting fresh.

Atomic replacement is not concurrency control or a database transaction.
Concurrent writers remain last-writer-wins, and complete power-loss durability
depends on the filesystem. A custom repository can fail after an ambiguous
commit; Agent reports failure rather than promising rollback. Cancellation of
a blocking file operation also cannot guarantee that an already-started write
was undone. Use revision/idempotency checks in application-owned storage.

The existing agent-loop deadline does not cover session loading/saving or
automatic memory operations outside the loop. Applications needing an overall
request/storage timeout must apply that boundary separately. Firm/matter access,
history retention and shared-conversation policy remain application rules.

Study `tests/test_session_failures.py`, the Agent session helpers in
`agents/agent.py`, `agents/session.py`, and `SessionPersistenceError` in `errors.py`.
