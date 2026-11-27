# Sophons: agentic engineering review and Refile integration contract

Reviewed 16 October 2026 against the local checkout at commit `a81dcce083c8ecb3e81b197ac34fcaaa0d90cc3d`, including the existing untracked companion packages. This is a documentation review and implementation backlog. It does not claim the proposed changes are implemented.

## Decision

Use Sophons as Refile's agent runtime behind an application-owned adapter. Keep the public model, tool, structured-output, lifecycle, evaluation and persistence seams. Start with one read-only document assistant. Add graphs, swarms and long-term memory only for demonstrated requirements.

Sophons is sufficiently implemented to build and test that first integration. It should not be treated as a complete durable workflow engine or as Refile's authorization boundary. Several concrete SDK issues below should be addressed before depending on their affected behavior.

## What exists now

| Capability | Evidence in this checkout | Practical limit |
|---|---|---|
| Agent construction | `src/sophons/agents/agent.py:73-113`; public exports at `agents/__init__.py:5-60` | Constructor accepts a model object, tools, Pydantic output type, limits, guardrails, approver, session and memory managers. |
| Async execution | `agents/agent.py:119-164`, `217-245` | Use `await agent.run(...)` inside FastAPI. `run_sync` rejects an already-running event loop. |
| Tools | `tools/base.py:10-39`; `tools/decorator.py:11-89` | Sync and async tool protocols exist. Generated schema is model-facing metadata; it is not runtime argument validation. |
| Provider abstraction | `models/chat.py:12-44`; public lazy imports at `models/__init__.py:54-95` | `ChatModel`/`AsyncChatModel` expose `invoke(messages, tools=None)`. No tenant-aware model router is implemented here. |
| Limits, retries and cancellation | `agents/state.py:12-37`, `66-118`; `agents/control.py:29-109`; `tests/test_retry_deadlines.py` | Counts main-model attempts and admitted tool calls. Limits do not include all automatic memory or provider-internal work. |
| Guardrails and approval | `guardrails/base.py:8-64`; `guardrails/approval.py:11-36`, `79-115`; `agents/loop.py:598-647` | Confirm without an approver fails closed. Approval is awaited during the run; it is not a persisted approval workflow. |
| Structured output | `agents/loop.py:314-406`; `tests/test_structured_output_guardrails.py` | Pydantic validation runs when the model selects the output tool. A plain text completion can still report success with no typed output (S7). Refile must validate citations, authorization and business meaning too. |
| Streaming | `agents/agent.py:166-215` | Deltas are explicitly provisional before output validation. Async-model native streaming is not used by the loop's current branch at `agents/loop.py:560-566`; test the actual chosen adapter. |
| Sessions | `agents/session.py:18-43`, `49-55`; `agents/agent.py:388-415` | Core persistence saves the user input and final assistant text, not the complete model/tool trajectory or a workflow checkpoint. |
| Actor-bound memory client | `src/sophons/memory/namespace.py`; `src/sophons/memory/client.py` | Core memory resolves actor/session namespace templates and keeps storage operations inside that resolved namespace. This is safer than constructing an unbound store over shared storage. |
| PostgreSQL companion sessions | `packages/sophons-postgresql-session-manager/src/sophons_postgresql_session_manager/sessions.py:79-133` | Exact namespace plus revision/generation checks exist. Per `docs/memory/postgres-sessions.md:111-120`, create a manager per execution; the app owns the pool and accepted-result transaction. |
| Graph and Swarm | `tests/test_multiagent_graph.py`, `tests/test_multiagent_swarm.py` | Execution is implemented. `graph/runtime.py:362-370` and `swarm/runtime.py:303-311` explicitly raise `NotImplementedError` for state serialization/restoration. Durable resume remains planned. |
| Evaluations and tracing | `evals/runner.py:88-166`; `observability/telemetry.py:16-36` | EvalRunner and OTel exist. They do not establish application approval, durable audit, deployment readiness or permission correctness. |

Paths in this table are relative to the repository root, with omitted `src/sophons/` prefixes in repeated source references.

The `openai` install extra in `pyproject.toml:14` should not be confused with a public `OpenAIModel`: that name is not exported in `models/__init__.py:54-75`. Use a verified existing adapter or implement a new provider adapter and its contract tests before promising support.

## Concrete findings

Priorities: **P1** should be resolved before using the affected path with confidential multi-tenant data; **P2** should be resolved before relying on the affected feature in production. These are source-supported triggers, not claims that a deployed application has already leaked data.

### S1 — P1: core memory reads do not consistently enforce the actual entry's namespace

**Evidence:** `src/sophons/memory/long_term/store.py:125-127` returns an ID lookup without a policy check. `store.py:151-173` checks the requested namespace, accepts retriever IDs, fetches by those IDs, then returns entries without rechecking their namespace. The documented store responsibilities include namespace access control at `store.py:58-64`.

**Trigger and consequence:** a caller knows an ID from a forbidden namespace, or a custom/stale/incorrectly configured retriever returns that ID for an allowed query. An unwrapped core `MemoryStore` over shared storage returns the foreign record. A synthetic offline probe confirmed both paths with namespaces `("tenant", "A")` and `("tenant", "B")`.

**Existing mitigation to retain:** `MemoryConfig` binds managers and stores to the
namespace resolved from its actor/session configuration. This
finding does not say that path has the same demonstrated escape.

**Adaptation:** enforce policy on ID reads and validate hydrated search results against the requested scope before returning them. Keep storage-level authorization before fetching/ranking as well; filtering an already-disclosed record is insufficient for Refile. Document whether each method means exact namespace or deliberately permitted subtree scope.

**Acceptance:** deterministic tests deny foreign-ID reads, exclude foreign retriever hits, exclude expired/invalidated search hits, and keep permitted namespace behavior working. Test both direct core use and `MemoryConfig`-bound managers. Refile additionally proves unauthorized records never enter a model request, tool response, trace or citation.

### S2 — P1: model/runtime exceptions can enter public results and traces unsanitized

**Evidence:** `src/sophons/agents/loop.py:480-498` records the original exception, sets span status to `str(error)`, and returns `message=str(error)`. `agents/retry.py:274-292` logs exception representations. `integrations/models/anthropic.py:39` and `integrations/models/bedrock.py:83` call provider clients without normalizing their exceptions. In contrast, tool failures are deliberately sanitized at `agents/loop.py:670-677` and tested in `tests/test_tool_error_safety.py`.

**Trigger and consequence:** an unnormalized provider/custom model exception contains request content, a signed URL or another private detail. A synthetic exception sentinel appeared in `AgentResult.message`; that path can expose it to an API/UI that treats the result as display-safe, and current OTel recording can export it.

**Adaptation:** extend the existing tool/session error discipline to model, context, guardrail and lifecycle failures. Return a safe category and opaque diagnostic ID; retain original causes only in an explicitly controlled diagnostic channel. Replace raw retry/error logging and automatic exception events with sanitized attributes by default. Give every provider adapter the same neutral error contract.

**Acceptance:** a fake error containing a synthetic secret is absent from result/message/error fields, model context, normal logs and captured span attributes/events. Retryable categories still retry; authentication/invalid-request categories do not. Provider failures retain controlled cause chains without automatic content export.

### S3 — P2: tool policy and approval requests lose invocation identity

**Evidence:** `GuardrailContext` supports `session_id` and metadata (`guardrails/base.py:11-18`); `ApprovalRequest` does too (`guardrails/approval.py:11-20`). However, `agents/loop.py:601-603` creates tool context without the session, and `loop.py:615-620` creates the approval request without it. `_execute_tool` itself receives no session or invocation context (`loop.py:571-577`).

**Trigger and consequence:** a shared callback routes approvals or checks access by `request.session_id`; `agent.run(..., session_id="tenant-A-session")` produces an approval whose `session_id` is `None`. A synthetic callback confirmed this. A careful integration can reject it, but cannot rely on SDK context to identify the pending action.

**Adaptation:** propagate immutable caller-supplied invocation context through model/tool hooks, policy checks and approval requests. Define a small generic envelope containing opaque run ID, session ID and safe metadata; avoid importing Refile tenant/business types into Sophons. Refile binds actor/tenant/collection authority in its own adapter and services. Until propagation exists, construct a per-execution callback/tool instance with trusted context rather than mutable global tenant state.

**Acceptance:** two interleaved executions receive the correct distinct session/run context in every callback; missing/invalid authority fails closed; altered model arguments cannot change ownership. If Refile persists approvals, bind them to tenant, actor, action, argument hash, policy version and expiry, and reauthorize at execution. A session ID alone never grants access.

### S4 — P2: automatic memory extraction runs after failed/blocked runs

**Evidence:** `MemoryConfig` describes extraction after a successful response at `agents/memory.py:14-17`, but `Agent.run` always calls `_add_memory` after saving (`agents/agent.py:157-164`), and `_add_memory` checks only configuration, not `result.success` (`agent.py:345-354`).

**Trigger and consequence:** a model failure, guardrail rejection or a budget stop returns a failed result, but extraction can still process the original input and failure text. A synthetic memory spy confirmed extraction on a failed run. This may create unwanted durable memories and provider calls after the main request has failed. Session-save failure returns earlier and is a separate path.

**Adaptation:** make successful, policy-approved turns the default extraction eligibility condition. If collecting failed-turn operational memories is needed, expose a separate explicit policy and keep it out of user facts. Define safe outcomes for extraction failure after session saving rather than letting an unclassified exception obscure completed work.

**Acceptance:** failure, guardrail, cancellation and exhausted-limit outcomes perform zero default extractor calls; a successful turn performs one eligible extraction; disabled extraction remains disabled. Test extraction timeout/failure and ensure Refile cannot publish an uncommitted answer or silently repeat tool side effects.

### S5 — P2: evaluation can report a failed run as passing

**Evidence:** `evals/runner.py:132-166` consumes `.message` and `.tool_uses` but does not inspect `.success`, `.stop_reason` or tool-result failure status. `TrialResult.passed` uses only evaluator scores (`runner.py:28-30`).

**Trigger and consequence:** a failed `AgentResult` with `StopReason.SESSION_ERROR`, no tool uses and a case expecting no tools passes `TrajectoryEvaluator`; a synthetic offline reproduction reported `pass_rate == 1.0`. A good-looking answer or matching tool request is not proof the run persisted or the tool succeeded.

**Adaptation:** add an explicit execution-outcome gate or strict result adapter before quality scoring. Keep compatibility with generic agents by making their success contract explicit. Separate task success, security assertions and quality scores, and make skipped required evaluations visible as an incomplete gate.

**Acceptance:** `ERROR`, `SESSION_ERROR`, cancelled/deadline/budget exits and required tool failures cannot make a release gate green. Test repeated trials, required evaluator skips, forbidden extra tool calls and a correct-looking answer with an unsuccessful execution. Keep judge model calls isolated from production side effects.

### S6 — P2: tool schemas need a runtime validation boundary

**Evidence:** `tools/decorator.py:20-24` invokes the function with raw arguments. `decorator.py:38-89` generates a limited schema, while `agents/loop.py:663-668` dispatches without validating against `args_schema`. Python type hints do not validate values at runtime. The decorator wraps an async function as a sync `FunctionTool`, placing its coroutine inside `{"result": ...}` rather than awaiting it.

**Trigger and consequence:** malformed or extra model arguments reach a tool body; side effects may occur before serialization fails. A decorated async function can produce an unserializable coroutine result. The ordinary `AsyncTool.call` protocol is supported; the decorator limitation should not be generalized to all async tools.

**Adaptation:** validate arguments before invoking a tool, preferably through explicit Pydantic input models or a documented equivalent. Validate again after guardrail argument transformations. Either add a genuine async function wrapper or reject async decorated functions clearly until supported. Reject duplicate registered names, including collisions with the structured-output tool, rather than silently overwriting the dictionary at `agents/loop.py:107-120`.

**Acceptance:** wrong types, missing/extra arguments, transformed invalid arguments and duplicate names fail before a side-effect counter changes. Async decorated tools are awaited exactly once or fail at registration. Refile exposes document IDs and typed operations, never arbitrary SQL, file paths or ambient credentials.

### S7 — P2: configured typed output is not a required completion condition

**Evidence:** `agents/loop.py:118-120` registers the output tool; `loop.py:314-406` validates calls to it. But an ordinary final response follows `loop.py:441-474`, sets `success=True` and does not supply `output`.

**Trigger and consequence:** the model ignores the output tool and returns prose despite `output_type=Answer`. A synthetic probe returned `success=True, output=None`. A consumer relying only on `.success` can accept a response that never satisfied its required schema.

**Adaptation:** make the configured output contract explicit: either require a typed result with bounded correction before successful completion, or offer a clearly documented explicit permissive mode. Refile must require an instance of its output model and verify its business invariants before accepting an answer regardless of the SDK flag.

**Acceptance:** a fake model returning only prose cannot successfully satisfy a required output contract; corrected valid output passes, exhausted correction has a typed failure, and ordinary untyped agents retain their existing text behavior.

### S8 — P2: malformed judges and skipped required checks can make an evaluation green

**Evidence:** `src/sophons/evals/faithfulness.py:132-139` maps malformed/non-list JSON to an empty claim list; `evaluate()` at `:62-75` treats an empty list as perfect faithfulness. `evals/runner.py:143-157` records an evaluator `ValueError` as skipped, while `TrialResult.passed` at `:28-30` does not require skipped dimensions to be present.

**Offline reproductions:** a fake judge returning `not valid JSON` for an answer claiming perpetual retention against a 30-day source returned `passed=True, score=1.0` and reason `Answer asserts no factual claims.` A passing trajectory plus a fake missing-faithfulness evaluator returned `passed=True, pass_rate=1.0` with that evaluator listed as skipped. These are separate from S5's failed-execution case.

**Adaptation:** parse judge output strictly into a list of nonempty claim strings; malformed output is JudgeError/ERROR/INCONCLUSIVE, not an empty valid result. Define required evaluators/dimensions for a gate and treat their absence as incomplete/failing. Keep optional exploration skips available, explicitly distinguished from required release checks. Do not hide evaluator bugs by interpreting every ValueError as missing input.

**Acceptance:** malformed JSON, non-list values, invalid claim items and missing required checks cannot produce a passing gate; valid abstention remains distinct and needs task-relevance evaluation. Test outcome status, evaluator coverage, repeated trials and exception handling with fake judges. The scratch reproduction is `work/agentic-eval-offline-repro.py` in the Refile review workspace; it requires only the existing local SDK environment, makes no network/model call and does not modify this repository.

### S9 — P2: the inspected CI workflow does not cover the core runtime suite

**Evidence:** `.github/workflows/memory-packages.yml:45-51` runs companion suites and four selected memory/session files. It does not run the wider runtime/tool-budget/retry/guardrail/streaming/evaluation suites under `tests/`. This workflow is existing untracked work in the inspected tree; there may be other checks outside this checkout, which were not verified.

**Adaptation:** preserve the existing Python matrix, companion builds and installed-wheel checks and add a required offline core suite with its declared test extras. Ensure PR-event coverage and confirm actual required checks in repository settings. Test the immutable core and companion artifacts used by consumers, rather than only editable source paths. Keep live-provider and real-PostgreSQL checks explicit and report unavailable/skipped coverage.

**Acceptance:** a regression to a core budget, guardrail, cancellation, typed-output or evaluator fixture fails the PR's required check; source and installed-package smoke tests identify the same revision. No claim is made here that GitHub settings or these jobs were exercised remotely.

## Integration gaps that are already documented, not newly discovered bugs

1. **An invocation deadline is not an end-to-end deadline.** Session load/save and automatic memory run outside `AgentLoop` (`agents/agent.py:141-161`; `docs/runtime_controls.md:51-53`). `max_tokens` is checked using observed usage after responses (`agents/state.py:114-117`; `agents/loop.py:288-291`), so it is not a preauthorized financial ceiling. Refile must enforce an outer request/job deadline, provider timeouts, concurrency, tenant quota reservation and final reconciliation. Budget all memory, summarization, embedding and judge requests too.
2. **Cancellation cannot undo a side effect.** `agents/control.py:75-80` explicitly states that stopping a wait cannot kill a Python thread. Keep synchronous I/O bounded and require idempotency/transactional commands for writes. A cancellation result does not establish rollback. The first Refile tool should be read-only.
3. **Model routing and egress policy belong above the chosen adapter.** The current constructor takes a model object. Refile selects approved provider/model/region/endpoint and permitted data classification before constructing the Agent; deployment network controls enforce the approved destination. No prompt text, tenant-supplied URL or cached model choice may override that decision. Missing/changed permissions fail closed. A future generic capability/egress interface in Sophons can support this policy, but is not present now.
4. **Session persistence is not checkpoint/replay.** The core Agent saves only the user message and final assistant text. Graph/Swarm serialization raises `NotImplementedError`. A serialized `Interrupt` does not constitute a resumable run. Refile must keep durable jobs, event records, approval records, checkpoints and idempotency in its own workflow/application layer. Initially rerun only safe read-only phases; do not advertise crash-safe replay of arbitrary tool effects.
5. **Streaming output crosses boundaries before final validation.** `Agent.stream` explicitly documents this at `agents/agent.py:183-186`. For protected content, Refile must enforce authorization before retrieval/model input and decide whether to buffer output until output policy/citation checks pass. Do not send raw `BeforeToolCall`/`AfterToolCall` objects to a browser; they contain tool arguments/results.
6. **Hooks and OTel are not a transaction log.** Hooks invoke synchronous callbacks directly (`agents/hooks.py:205-217`). A callback can block or raise, and trace export is not proof a result committed. Use nonblocking sanitized observation callbacks. Refile's accepted result and durable audit/outbox are application-owned; tracing provides correlation and performance evidence.

## Keep the ownership boundary explicit

| Sophons owns reusable mechanics | Refile owns product authority and durable state |
|---|---|
| Model protocols, provider translation, normalized failures | Approved provider/model/region/data-classification routing |
| Agent loop, attempt/tool limits, cancellation semantics | Whole-operation deadline, quotas, cost reservation, reconciliation |
| Tool interfaces and safe admission hooks | Authentication, tenant/collection/document access, operation policies |
| Structured output validation mechanisms | Citation existence/ownership, source version, completeness and business invariants |
| Session/memory interfaces and generic adapter behavior | Retention, revocation, encryption, exact authenticated scope and database row policies |
| Hook/event schemas, OTel instrumentation, eval runner | Durable job/event/approval records, idempotency, release criteria and production operations |

**No Sophons agent, prompt, hook or model-facing tool receives a Refile business database connection or arbitrary query executor.** A Refile-owned tool calls a narrow application service using authenticated context; that service authorizes the operation, queries its repository and returns a minimized typed result. A generic PostgreSQL session adapter may use a narrowly permissioned app-supplied session repository/client. That does not permit querying document, billing, tenant or authorization tables from the SDK.

Namespaces should encode the actual scope, for example tenant + actor + workspace/collection + purpose as required by Refile's sharing rules. Derive values from trusted server context, never from the prompt. Revalidate current permissions before retrieval and before disclosing or committing a result; an opaque session key and memory namespace are addressing mechanisms, not authorization proofs.

Use a separate per-execution `Agent`/policy/tool/session-manager assembly while sharing caller-owned connection pools and safe provider clients. In particular, do not share the PostgreSQL session manager's mutable revision map between concurrent conversation executions (`docs/memory/postgres-sessions.md:111-113`).

## First Refile vertical slice using the verified public API

This is an integration shape, not shipped Refile code. `approved_model`, `authorized_search_tool` and `authorized_history` are constructed by Refile after authenticating the actor and validating the requested scope. MVP deliberately uses the public AgentLoop API without automatic SDK session/memory persistence, as Bafa does; Refile stages and accepts canonical history itself.

```python
from sophons.agents import AgentLoop, RunLimits, no_retry
from sophons.guardrails import GuardrailChain, ToolPermissionGuardrail

loop = AgentLoop(
    model=approved_model,
    tools=[authorized_search_tool],
    output_type=AnswerWithCitations,  # Refile-owned Pydantic model
    retry_strategy=no_retry(),
    limits=RunLimits(
        max_steps=4,
        max_model_calls=4,
        max_tool_calls=3,
        max_runtime_seconds=30,
    ),
    guardrails=GuardrailChain([
        ToolPermissionGuardrail(allowed={authorized_search_tool.name})
    ], mode="enforce"),
)
result = await loop.run(question, messages=authorized_history)
```

The example deliberately omits SDK sessions and long-term memory. Turn them on only after the selected store, staged-write semantics, extraction eligibility, authorization, revocation and retention behavior have acceptance tests. It does not treat ToolPermissionGuardrail as tenant authorization: the tool and model wrappers enforce Refile policy, deadlines and egress. Refile must apply its total deadline outside this call, gate on `result.success`, validate `result.output` and cited source versions, and commit the accepted result through its own service. An END_TURN flag alone is insufficient evidence that the answer is grounded or authorized.

The first proof should use a deterministic fake `ChatModel` and a fake Refile service: one allowed question retrieves an owned document and produces verified citations; a foreign document attempt produces zero disclosure; timeout, duplicate delivery and persistence failure produce explicit terminal outcomes. A paid provider is a separate bounded smoke check once these pass.

## Small PR sequence for Sophons

Each row is a separate, reviewable candidate PR. Refile can proceed with read-only fake-model integration while the relevant SDK fixes are reviewed; do not block unrelated foundation work behind every future feature.

| Order | PR | Required evidence |
|---|---|---|
| 1 | Enforce core memory read/hydration scope (S1), retaining scoped-client protections | Foreign-ID and faulty-retriever regressions; normal core memory behavior |
| 2 | Sanitize runtime/provider errors and telemetry (S2) | Synthetic-secret assertions across public outputs, retry logs and exported spans |
| 3 | Preserve invocation context through tool policy/approval (S3) | Concurrent executions cannot exchange context; fail-closed missing context |
| 4 | Make automatic extraction eligibility/failure explicit (S4) | Failed, blocked, cancelled and exhausted runs never extract by default |
| 5 | Validate tool admission and decorator behavior (S6) | Invalid arguments and duplicate names cause zero side effects; explicit async behavior |
| 6 | Gate evals on execution, valid judges and required checks (S5/S8) | Failed execution, malformed judge output or missing required dimensions cannot pass |
| 7 | Enforce configured required output (S7) | A prose-only completion cannot pass the typed-output contract |
| 8 | Close provider parity one adapter at a time | Common neutral errors, usage, bounded SDK retries, timeouts and tested stream behavior |
| 9 | Stabilize core CI, release/import surface and capability docs (S9) | Required core regressions, clean wheels, public imports and consumer contract checks |
| Later | Add versioned checkpoints/durable resume only when a consumer needs them | Crash/restart, schema migration, argument-bound approval and side-effect deduplication tests |

The companion packages already have a useful release verification workflow in the untracked `.github/workflows/memory-packages.yml:35-63`: matrix tests, distribution builds and installed-wheel checks. Preserve and review that work rather than recreating it. This review did not execute GitHub CI or certify those jobs green.

Core and companion versions currently read `0.1.0`; the companions declare `sophons>=0.1.0,<0.2` (`pyproject.toml:3`; companion `pyproject.toml:3-7`). Refile should lock an exact reviewed artifact/commit with hashes and record it in run metadata. Avoid a production dependency on an editable sibling directory. Update public `sophons.agents`, `sophons.models`, `sophons.tools`, `sophons.guardrails` and companion contracts deliberately; do not import internal `AgentLoop` attributes from Refile.

For each PR: agree on behavior and acceptance cases, implement on a feature branch, run offline regressions, inspect the diff, commit/push, open a draft PR, review findings, then walk through the final execution path and limitations with the human owner before merging. Record prompt/tool/schema/model-policy/eval-dataset versions when the change affects agent behavior. Code review and behavioral evals answer different questions and both matter.

## Verification performed for this review

- Existing `.venv/bin/python`, Python 3.13.2; no dependency install or model/network call.
- A selected core suite covering public imports, tool/decorator integration, budgets, deadlines, cancellation, error safety, session failures, approval, agent memory, eval runner, graph/swarm and OTel: **114 passed in 0.70s**.
- Companion suites with `SOPHONS_TEST_POSTGRES_DSN` explicitly empty and their source directories on `PYTHONPATH`: **25 passed, 7 skipped in 0.12s**. The seven real PostgreSQL tests were skipped. Live PostgreSQL transaction behavior and installed distributions were not independently verified here.
- Synthetic in-process probes reproduced S1, S2, S3, S4, S5 and S7 without reading user data or credentials. S6 follows the inspected dispatch/decorator implementation and was not separately executed as a regression.
- Independent fake-judge probes reproduced both S8 paths without provider/model calls; S9 was inspected from the existing workflow, not executed as GitHub CI.
- `PYTHONDONTWRITEBYTECODE=1` and pytest `-p no:cacheprovider` kept verification from changing repository caches. Existing dirty/untracked files were preserved, and no application code, Git history or remote was changed.

These passing tests establish the existing covered behavior. They do not dismiss the demonstrated gaps: add the specific regression cases in the candidate fixes before calling them resolved.
