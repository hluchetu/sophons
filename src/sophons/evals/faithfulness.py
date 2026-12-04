from __future__ import annotations

import asyncio
import json
from collections import Counter
from collections.abc import Sequence
from typing import Any, Literal

from sophons.evals.base import EvalResult, EvalScore
from sophons.evals.judges import JudgeError
from sophons.models import Message

Grade = Literal[
    "stated", "implied", "common_knowledge", "field_knowledge", "not_supported"
]
Strictness = Literal["strict", "normal", "lenient"]

GRADES: tuple[Grade, ...] = (
    "stated",
    "implied",
    "common_knowledge",
    "field_knowledge",
    "not_supported",
)

# Which grades count as supported at each strictness level.
ACCEPTED: dict[Strictness, frozenset[str]] = {
    # Only what the context actually says, in any wording.
    "strict": frozenset({"stated"}),
    # Plus plain inferences from the context and facts everyone knows, such as
    # the ordinary meaning of words. Nothing an expert had to supply.
    "normal": frozenset({"stated", "implied", "common_knowledge"}),
    # Plus standard, uncontroversial knowledge of the field (for domains such
    # as cooking or how-to help, where an answer may add usual practice).
    "lenient": frozenset({"stated", "implied", "common_knowledge", "field_knowledge"}),
}

_DECOMPOSE_SYSTEM = (
    "You extract factual claims. Given an answer, list every atomic factual "
    "claim it asserts, one self-contained statement each. Instructions that "
    'carry facts are claims: turn them into statements ("bake at 220°C for '
    '30 minutes" -> "The bread is baked at 220°C for 30 minutes."). Skip '
    "opinions, hedges, and generic advice that states no fact (e.g. 'you may "
    "want to ask an expert', 'keep a copy'). Skip statements about what a "
    "document, context or source does or does not say (e.g. 'the source does "
    "not say how long it takes'): they are not claims about the world. "
    "Respond with only a JSON array of strings, no prose, no code fences. If "
    "there are no factual claims, respond with []."
)

_VERIFY_JSON_SYSTEM = """\
You are a fair faithfulness evaluator. Given numbered claims and a context, \
grade each claim against the context:
- "stated": the context says it, in any wording.
- "implied": it follows plainly from the context. This includes a specific \
case of a general rule the context states (rule: "all staff must wear \
badges"; claim: "a cashier must wear a badge").
- "common_knowledge": the context does not say it, but virtually everyone \
knows it, including the ordinary meaning of everyday words ("a cashier is a \
member of staff", "a week has seven days").
- "field_knowledge": the context does not say it, but it is standard, \
uncontroversial knowledge or practice in the field that an expert would \
confirm ("preheat the oven before baking").
- "not_supported": it adds a specific detail about this particular subject \
that the context does not give or plainly imply (a number, amount, date, \
name, condition, exception or consequence), or it contradicts the context. A \
general fact or usual practice is common_knowledge or field_knowledge, not \
not_supported, even when the context does not mention it.
Grade what a careful reader would accept, not only the context's exact \
words.{examples}
Respond with only a JSON object, no prose, no code fences, in this shape: \
{{"reason": "<one-sentence summary>", "claims": [{{"claim": "<claim>", \
"grade": "stated" | "implied" | "common_knowledge" | "field_knowledge" | \
"not_supported", "evidence": "<supporting quote from the context, or null>", \
"reason": "<why>"}}]}}"""

EVALUATOR_VERSION = "v2"


class FaithfulnessEvaluator:
    """
    Is the answer grounded in the retrieved context?

    Decompose-then-verify (the RAGAS pattern): split the answer into atomic
    claims, then grade every claim against the context. Catches the mixed
    answer — mostly grounded, one invented sentence — that a single
    "is this faithful?" call waves through.

    Each claim gets one of five grades: ``stated``, ``implied`` (a plain
    inference, such as a specific case of a general rule),
    ``common_knowledge`` (what everyone knows, including the meaning of
    words), ``field_knowledge`` (standard practice an expert would confirm)
    or ``not_supported``. ``strictness`` decides which count as supported:

    - ``"strict"``:  stated only.
    - ``"normal"``:  stated, implied or common knowledge (default). Suits
      answers that must stay within their sources, such as law or policy.
    - ``"lenient"``: also field knowledge. Suits how-to help, where an answer
      may add usual practice the sources take for granted.

    New specific details (numbers, names, conditions, consequences) fail at
    every level.

    The score is the share of claims that count as supported; the run passes
    only if all of them do. ``examples`` lets an app teach the judge its own
    borderline cases: a list of ``{"claim", "grade", "reason"}`` dicts, with
    an optional ``"context"``.
    """

    def __init__(
        self,
        model: Any,
        *,
        strictness: Strictness = "normal",
        examples: Sequence[dict[str, str]] | None = None,
    ) -> None:
        if strictness not in ACCEPTED:
            raise ValueError(f"strictness must be one of {sorted(ACCEPTED)}.")
        for example in examples or []:
            if example.get("grade") not in GRADES or not example.get("claim"):
                raise ValueError(
                    f"each example needs a 'claim' and a 'grade' from {GRADES}."
                )
        self.model = model
        self.strictness: Strictness = strictness
        self.examples = list(examples or [])

    async def evaluate(
        self,
        question: str,
        answer: str,
        *,
        context: str | None = None,
        reference: str | None = None,
        tool_calls: list[str] | None = None,
        expected_tools: list[str] | None = None,
        expected_tool_calls: list[dict[str, Any]] | None = None,
        actual_tool_calls: list[dict[str, Any]] | None = None,
    ) -> EvalResult:
        if context is None:
            raise ValueError("FaithfulnessEvaluator requires the retrieved context.")

        claims = await self._decompose(answer)
        if not claims:
            score = EvalScore(
                dimension="faithfulness",
                passed=True,
                score=1.0,
                reason="Answer asserts no factual claims.",
                metadata=self._metadata(claims=[], verdicts=[]),
            )
            return EvalResult(question=question, answer=answer, scores=[score])

        score = await self._verify_claims(claims, context, question)
        return EvalResult(question=question, answer=answer, scores=[score])

    def _metadata(
        self, *, claims: list[str], verdicts: list[dict[str, Any]]
    ) -> dict[str, Any]:
        counts = Counter(v["grade"] for v in verdicts)
        return {
            "evaluator": "FaithfulnessEvaluator",
            "evaluator_version": EVALUATOR_VERSION,
            "strictness": self.strictness,
            "claims": claims,
            "claim_verdicts": verdicts,
            "grade_counts": {grade: counts.get(grade, 0) for grade in GRADES},
            # How much the answer leans on inference rather than the context's
            # own words: worth watching even when it passes.
            "implied_claims": counts.get("implied", 0),
            "unsupported_claims": [v["claim"] for v in verdicts if not v["supported"]],
        }

    def _verify_prompt(self) -> str:
        if not self.examples:
            return _VERIFY_JSON_SYSTEM.format(examples="")
        lines = ["\n\nExamples from this application:"]
        for example in self.examples:
            line = f'- claim: "{example["claim"]}"'
            if example.get("context"):
                line += f' | context: "{example["context"]}"'
            line += f" -> {example['grade']}"
            if example.get("reason"):
                line += f" ({example['reason']})"
            lines.append(line)
        return _VERIFY_JSON_SYSTEM.format(examples="\n".join(lines))

    async def _verify_claims(
        self, claims: list[str], context: str, question: str = ""
    ) -> EvalScore:
        """Grade each claim against the context; one verdict per claim."""
        numbered = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(claims))
        messages = [
            Message(role="system", content=self._verify_prompt()),
            Message(
                role="user",
                # The question says what the claims are about ("my child" at school),
                # so a specific case can be matched to a general rule. It is never
                # evidence for a claim.
                content=(
                    f"# Question (what the claims are about; not evidence)\n"
                    f"{question or '(not given)'}\n\n"
                    f"# Claims\n{numbered}\n\n# Context\n{context}"
                ),
            ),
        ]
        accepted = ACCEPTED[self.strictness]

        last_error: Exception | None = None
        for _ in range(2):  # one retry on a malformed reply
            response = self.model.invoke(messages)
            if asyncio.iscoroutine(response):
                response = await response
            try:
                summary, verdicts = _parse_claim_verdicts(
                    response.content, expected_count=len(claims)
                )
            except ValueError as error:
                last_error = error
                continue

            for verdict in verdicts:
                verdict["supported"] = verdict["grade"] in accepted
            supported = sum(1 for v in verdicts if v["supported"])
            return EvalScore(
                dimension="faithfulness",
                passed=supported == len(verdicts),
                score=supported / len(verdicts),
                reason=summary,
                metadata=self._metadata(claims=claims, verdicts=verdicts),
            )

        raise JudgeError(
            f"faithfulness verifier returned no usable verdicts: {last_error}"
        )

    async def _decompose(self, answer: str) -> list[str]:
        """Split the answer into atomic factual claims.

        A reply that is not a JSON array is retried once and then raises
        ``JudgeError``: treating it as "no claims" would score any answer as
        perfectly faithful.
        """
        messages = [
            Message(role="system", content=_DECOMPOSE_SYSTEM),
            Message(role="user", content=answer),
        ]
        last_error = ""
        for _ in range(2):
            response = self.model.invoke(messages)
            if asyncio.iscoroutine(response):
                response = await response

            text = response.content.strip()
            if text.startswith("```"):
                text = text.strip("`").removeprefix("json").strip()
            try:
                claims = json.loads(text)
            except ValueError as error:
                last_error = str(error)
                continue
            if isinstance(claims, list):
                return [str(c) for c in claims if str(c).strip()]
            last_error = f"expected a JSON array, got {type(claims).__name__}"
        raise JudgeError(f"claim extraction returned no usable list: {last_error}")


def _grade_of(item: dict[str, Any]) -> str:
    grade = item.get("grade")
    if grade in GRADES:
        return str(grade)
    # Older verifier replies used a boolean.
    if isinstance(item.get("supported"), bool):
        return "stated" if item["supported"] else "not_supported"
    raise ValueError(f"each claim verdict needs a 'grade' from {GRADES}")


def _parse_claim_verdicts(
    content: str, *, expected_count: int
) -> tuple[str, list[dict[str, Any]]]:
    """Parse the verifier's JSON reply. Raises ValueError on any bad shape."""
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()

    data = json.loads(text)  # ValueError on garbage
    if not isinstance(data, dict) or not isinstance(data.get("claims"), list):
        raise ValueError("expected a JSON object with a 'claims' array")

    raw = data["claims"]
    if len(raw) != expected_count:
        raise ValueError(f"expected {expected_count} claim verdicts, got {len(raw)}")

    verdicts: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("each claim verdict must be an object")
        evidence = item.get("evidence")
        verdicts.append(
            {
                "claim": str(item.get("claim", "")),
                "grade": _grade_of(item),
                "evidence": str(evidence) if evidence is not None else None,
                "reason": str(item.get("reason", "")).strip(),
            }
        )

    return str(data.get("reason", "")).strip(), verdicts
