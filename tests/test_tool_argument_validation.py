"""Tool arguments are checked against args_schema before the tool runs."""
from __future__ import annotations

from sophons import Message
from sophons.agents import Agent
from sophons.tools import tool
from sophons.tools.validation import validate_tool_args

SCHEMA = {
    "type": "object",
    "properties": {
        "account_id": {"type": "string"},
        "limit": {"type": "integer"},
        "currency": {"type": "string", "enum": ["KES", "USD"]},
        "tags": {"type": "array", "items": {"type": "string"}},
        "filter": {
            "type": "object",
            "properties": {"min_amount": {"type": "number"}},
            "required": ["min_amount"],
        },
    },
    "required": ["account_id"],
    "additionalProperties": False,
}


def test_valid_arguments_have_no_problems() -> None:
    args = {
        "account_id": "acc-1",
        "limit": 3,
        "currency": "KES",
        "tags": ["a"],
        "filter": {"min_amount": 1.5},
    }
    assert validate_tool_args(args, SCHEMA) == []


def test_missing_required_field() -> None:
    assert validate_tool_args({}, SCHEMA) == ["missing required field 'account_id'"]


def test_wrong_type() -> None:
    problems = validate_tool_args({"account_id": 42}, SCHEMA)
    assert problems == ["account_id must be string"]


def test_bool_is_not_an_integer() -> None:
    problems = validate_tool_args({"account_id": "a", "limit": True}, SCHEMA)
    assert problems == ["limit must be integer"]


def test_enum() -> None:
    problems = validate_tool_args({"account_id": "a", "currency": "EUR"}, SCHEMA)
    assert problems == ["currency must be one of: 'KES', 'USD'"]


def test_unexpected_field() -> None:
    problems = validate_tool_args({"account_id": "a", "raw": "{bad json"}, SCHEMA)
    assert problems == ["unexpected field 'raw'"]


def test_array_items() -> None:
    problems = validate_tool_args({"account_id": "a", "tags": ["ok", 3]}, SCHEMA)
    assert problems == ["tags[1] must be string"]


def test_nested_paths() -> None:
    problems = validate_tool_args({"account_id": "a", "filter": {}}, SCHEMA)
    assert problems == ["missing required field 'filter.min_amount'"]
    problems = validate_tool_args(
        {"account_id": "a", "filter": {"min_amount": "lots"}}, SCHEMA
    )
    assert problems == ["filter.min_amount must be number"]


def test_arguments_must_be_an_object() -> None:
    assert validate_tool_args("not a dict", SCHEMA) == ["arguments must be object"]


def test_no_schema_means_no_checks() -> None:
    assert validate_tool_args({"anything": 1}, None) == []
    assert validate_tool_args({"anything": 1}, {}) == []


def test_messages_never_echo_values() -> None:
    secret = "SECRET_TOKEN=synthetic-private-detail"
    problems = validate_tool_args({"account_id": "a", "limit": secret}, SCHEMA)
    assert problems == ["limit must be integer"]
    assert all(secret not in problem for problem in problems)


class CorrectingModel:
    """Sends bad arguments first, then good ones, then answers."""

    def __init__(self) -> None:
        self.calls = 0
        self.seen: list[list[Message]] = []

    def invoke(self, messages: list[Message], tools: list | None = None) -> Message:
        self.calls += 1
        self.seen.append(list(messages))
        if self.calls == 1:
            return _tool_call("bad", {"account": "acc-1"})
        if self.calls == 2:
            return _tool_call("good", {"account_id": "acc-1"})
        return Message(role="assistant", content="Your balance is 100 KES.")


def _tool_call(tool_use_id: str, args: dict) -> Message:
    return Message(
        role="assistant",
        content="",
        metadata={
            "tool_calls": [
                {"tool_use_id": tool_use_id, "name": "get_balance", "input": args}
            ]
        },
    )


def test_loop_returns_validation_error_and_model_recovers() -> None:
    ran_with: list[str] = []

    @tool
    def get_balance(account_id: str) -> dict:
        """Return the balance for an account at Mbali Bank."""
        ran_with.append(account_id)
        return {"balance": 100, "currency": "KES"}

    model = CorrectingModel()
    result = Agent(model=model, tools=[get_balance]).run_sync("What's my balance?")

    assert result.success is True
    assert ran_with == ["acc-1"]

    first, second = result.tool_results
    assert first.tool_use_id == "bad"
    assert first.status == "error"
    assert first.content == (
        "Invalid arguments for tool 'get_balance': "
        "missing required field 'account_id'; unexpected field 'account'"
    )
    assert second.status == "success"

    # The model saw the validation error before its second attempt.
    assert model.seen[1][-1].role == "tool"
    assert model.seen[1][-1].content == first.content
