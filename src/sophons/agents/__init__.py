from __future__ import annotations

from sophons.errors import SessionPersistenceError

from sophons.agents.agent import Agent
from sophons.agents.conversation import (
    ApproximateTokenCounter,
    ConversationManager,
    ContextBudgetExceededError,
    NullConversationManager,
    PrepareContext,
    SlidingWindowManager,
    SummarizationError,
    SummarizingManager,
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
    HookCallback,
    HookEventType,
    HookRegistry,
    MessageAdded,
    ModelStreamed,
)
from sophons.agents.loop import AgentLoop
from sophons.agents.memory import MemoryConfig, NamespaceResolver
from sophons.agents.output import OutputTool
from sophons.agents.responses import (
    AgentMetrics,
    AgentResult,
    StopReason,
    ToolResult,
    ToolUse,
)
from sophons.agents.retry import (
    BackoffSettings,
    RetryContext,
    RetryDecision,
    RetryPolicy,
    RetryStrategy,
    all_of,
    any_of,
    exponential_backoff,
    never,
    no_retry,
    on_exception,
    on_status_codes,
)
from sophons.agents.session import (
    FileSessionManager,
    InMemorySessionManager,
    SessionManager,
)
from sophons.agents.state import RunLimits, RunState

__all__ = [
    # Agent
    "Agent",
    "AgentLoop",
    "MemoryConfig",
    "NamespaceResolver",
    "OutputTool",
    # Responses
    "AgentMetrics",
    "AgentResult",
    "StopReason",
    "ToolUse",
    "ToolResult",
    # Hooks
    "HookRegistry",
    "HookCallback",
    "HookEventType",
    "AgentStarted",
    "AgentFinished",
    "AgentFailed",
    "AgentEnded",
    "BeforeModelCall",
    "AfterModelCall",
    "BeforeToolCall",
    "AfterToolCall",
    "MessageAdded",
    "ModelStreamed",
    # State
    "RunLimits",
    "RunState",
    # Conversation
    "ConversationManager",
    "NullConversationManager",
    "PrepareContext",
    "TokenCounter",
    "ApproximateTokenCounter",
    "SlidingWindowManager",
    "SummarizingManager",
    "ContextBudgetExceededError",
    "SummarizationError",
    # Retry
    "RetryStrategy",
    "RetryPolicy",
    "RetryContext",
    "RetryDecision",
    "BackoffSettings",
    "no_retry",
    "exponential_backoff",
    "never",
    "on_exception",
    "on_status_codes",
    "any_of",
    "all_of",
    # Session
    "SessionManager",
    "SessionPersistenceError",
    "InMemorySessionManager",
    "FileSessionManager",
]
