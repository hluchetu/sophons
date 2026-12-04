from __future__ import annotations

import json
from dataclasses import dataclass

import pytest

from sophons.evals import FaithfulnessEvaluator, JudgeError
from sophons.models import Message

CONTEXT = "No pupil shall be subjected to physical punishment. A breach is an offence."


@dataclass
class FakeResponse:
    content: str


class ScriptedJudge:
    """Replies in order: first the claim list, then the graded verdicts."""

    def __init__(self, *replies: object) -> None:
        self.replies = [r if isinstance(r, str) else json.dumps(r) for r in replies]
        self.seen: list[list[Message]] = []

    def invoke(self, messages: list[Message]) -> FakeResponse:
        self.seen.append(messages)
        return FakeResponse(self.replies.pop(0))


def verdicts(*grades: tuple[str, str]) -> dict:
    return {
        "reason": "graded",
        "claims": [
            {"claim": c, "grade": g, "evidence": None, "reason": ""} for c, g in grades
        ],
    }


CANING = [
    ("A teacher may not cane a pupil.", "implied"),  # specific case of the rule
    ("Physical punishment of a pupil is an offence.", "stated"),
]
WITH_MEANING = CANING + [("Caning is physical punishment.", "common_knowledge")]
WITH_PRACTICE = CANING + [("Schools keep discipline records.", "field_knowledge")]
FABRICATED = CANING + [("The fine is 50,000 shillings.", "not_supported")]


async def run(strictness: str, graded: list[tuple[str, str]]):
    judge = ScriptedJudge([c for c, _ in graded], verdicts(*graded))
    evaluator = FaithfulnessEvaluator(judge, strictness=strictness)  # type: ignore[arg-type]
    result = await evaluator.evaluate(
        "Can a teacher cane my child?", "...", context=CONTEXT
    )
    return result.scores[0], judge


@pytest.mark.asyncio
async def test_normal_accepts_a_specific_case_of_a_general_rule() -> None:
    score, _ = await run("normal", CANING)
    assert score.passed and score.score == 1.0
    assert score.metadata["implied_claims"] == 1
    assert score.metadata["grade_counts"]["stated"] == 1


@pytest.mark.asyncio
async def test_strict_rejects_implied_claims() -> None:
    score, _ = await run("strict", CANING)
    assert not score.passed
    assert score.score == 0.5
    assert score.metadata["unsupported_claims"] == ["A teacher may not cane a pupil."]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("strictness", "want_passed", "want_score"),
    [("strict", False, 1 / 3), ("normal", True, 1.0), ("lenient", True, 1.0)],
)
async def test_common_knowledge_counts_from_normal(
    strictness: str, want_passed: bool, want_score: float
) -> None:
    score, _ = await run(strictness, WITH_MEANING)
    assert score.passed is want_passed
    assert score.score == pytest.approx(want_score)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("strictness", "want_passed", "want_score"),
    [("strict", False, 1 / 3), ("normal", False, 2 / 3), ("lenient", True, 1.0)],
)
async def test_field_knowledge_counts_only_when_lenient(
    strictness: str, want_passed: bool, want_score: float
) -> None:
    score, _ = await run(strictness, WITH_PRACTICE)
    assert score.passed is want_passed
    assert score.score == pytest.approx(want_score)
    assert score.metadata["strictness"] == strictness


@pytest.mark.asyncio
@pytest.mark.parametrize("strictness", ["strict", "normal", "lenient"])
async def test_fabricated_detail_fails_at_every_level(strictness: str) -> None:
    score, _ = await run(strictness, FABRICATED)
    assert not score.passed
    assert "The fine is 50,000 shillings." in score.metadata["unsupported_claims"]


@pytest.mark.asyncio
async def test_claim_extraction_is_told_to_skip_hedges_and_advice() -> None:
    _, judge = await run("normal", CANING)
    extract_prompt = judge.seen[0][0].content
    assert "generic advice" in extract_prompt
    assert "does not say" in extract_prompt
    verify_prompt = judge.seen[1][0].content
    assert "specific case of a general rule" in verify_prompt
    assert "Can a teacher cane my child?" in judge.seen[1][1].content


@pytest.mark.asyncio
async def test_answer_with_only_hedges_is_faithful() -> None:
    judge = ScriptedJudge([])
    evaluator = FaithfulnessEvaluator(judge)
    result = await evaluator.evaluate(
        "q",
        "The source does not say how long it takes. You may want advice.",
        context=CONTEXT,
    )
    assert result.passed
    assert len(judge.seen) == 1  # nothing to verify


@pytest.mark.asyncio
async def test_unreadable_claim_list_is_an_error_not_a_pass() -> None:
    evaluator = FaithfulnessEvaluator(ScriptedJudge("not json", "still not json"))
    with pytest.raises(JudgeError):
        await evaluator.evaluate("q", "An answer.", context=CONTEXT)


@pytest.mark.asyncio
async def test_app_examples_are_added_to_the_verifier_prompt() -> None:
    judge = ScriptedJudge(
        ["A cashier must wear a badge."],
        verdicts(("A cashier must wear a badge.", "implied")),
    )
    evaluator = FaithfulnessEvaluator(
        judge,
        examples=[
            {
                "claim": "Managers must wear badges.",
                "context": "All staff must wear badges.",
                "grade": "implied",
                "reason": "managers are staff",
            }
        ],
    )
    await evaluator.evaluate("q", "a", context="All staff must wear badges.")
    prompt = judge.seen[1][0].content
    assert (
        'claim: "Managers must wear badges."' in prompt
        and "-> implied (managers are staff)" in prompt
    )


@pytest.mark.asyncio
async def test_old_boolean_verdicts_still_parse() -> None:
    judge = ScriptedJudge(
        ["x"], {"reason": "", "claims": [{"claim": "x", "supported": True}]}
    )
    result = await FaithfulnessEvaluator(judge, strictness="strict").evaluate(
        "q", "a", context="x"
    )
    assert result.passed
    assert result.scores[0].metadata["claim_verdicts"][0]["grade"] == "stated"


def test_bad_settings_are_rejected() -> None:
    with pytest.raises(ValueError):
        FaithfulnessEvaluator(object(), strictness="loose")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        FaithfulnessEvaluator(object(), examples=[{"claim": "x", "grade": "maybe"}])
