from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from sophons.evals.base import EvalResult, EvalScore

EVALUATOR_VERSION = "v0"

Match = Callable[[str, str], bool]
"""``match(retrieved_id, relevant_id)``: does this retrieved item count as that
relevant one? Defaults to equality. Use it when one relevant entry stands for
many items, e.g. any chunk of ``auth.md`` or any section of one Act."""


def _exact(retrieved: str, relevant: str) -> bool:
    return retrieved == relevant


def _grades(relevant: Sequence[str] | Mapping[str, float]) -> dict[str, float]:
    if isinstance(relevant, Mapping):
        return {key: float(grade) for key, grade in relevant.items() if grade > 0}
    return {key: 1.0 for key in relevant}


def _credit(
    retrieved: Sequence[str], grades: dict[str, float], k: int, match: Match
) -> list[tuple[int, str, float]]:
    """(rank, relevant id, grade) for each relevant item found in the top k.

    Each relevant item is credited once, at the first rank that matches it, so a
    retriever cannot raise its score by returning near-duplicates.
    """
    credited: list[tuple[int, str, float]] = []
    seen: set[str] = set()
    for rank, item in enumerate(retrieved[:k], start=1):
        for key, grade in grades.items():
            if key not in seen and match(item, key):
                seen.add(key)
                credited.append((rank, key, grade))
                break
    return credited


def hit_at_k(
    retrieved: Sequence[str],
    relevant: Sequence[str] | Mapping[str, float],
    k: int,
    *,
    match: Match = _exact,
) -> float:
    """1.0 if any relevant item is in the top k, else 0.0."""
    return 1.0 if _credit(retrieved, _grades(relevant), k, match) else 0.0


def recall_at_k(
    retrieved: Sequence[str],
    relevant: Sequence[str] | Mapping[str, float],
    k: int,
    *,
    match: Match = _exact,
) -> float:
    """Share of the relevant items found in the top k (1.0 when none are expected)."""
    grades = _grades(relevant)
    if not grades:
        return 1.0
    return len(_credit(retrieved, grades, k, match)) / len(grades)


def precision_at_k(
    retrieved: Sequence[str],
    relevant: Sequence[str] | Mapping[str, float],
    k: int,
    *,
    match: Match = _exact,
) -> float:
    """Share of the top k results that match some relevant item.

    Divides by the number of results actually returned (at most k), so a short,
    precise list is not punished for stopping early.
    """
    top = retrieved[:k]
    if not top:
        return 0.0
    keys = list(_grades(relevant))
    return sum(1 for item in top if any(match(item, key) for key in keys)) / len(top)


def reciprocal_rank(
    retrieved: Sequence[str],
    relevant: Sequence[str] | Mapping[str, float],
    k: int | None = None,
    *,
    match: Match = _exact,
) -> float:
    """1 / rank of the first relevant result (0.0 if none). Average it for MRR."""
    credited = _credit(retrieved, _grades(relevant), k or len(retrieved), match)
    return 1.0 / credited[0][0] if credited else 0.0


def ndcg_at_k(
    retrieved: Sequence[str],
    relevant: Sequence[str] | Mapping[str, float],
    k: int,
    *,
    match: Match = _exact,
) -> float:
    """Normalised discounted cumulative gain: ranking quality, with graded relevance
    when ``relevant`` maps ids to grades (higher is more relevant)."""
    grades = _grades(relevant)
    if not grades:
        return 1.0
    dcg = sum(
        grade / math.log2(rank + 1)
        for rank, _, grade in _credit(retrieved, grades, k, match)
    )
    ideal = sorted(grades.values(), reverse=True)[:k]
    idcg = sum(grade / math.log2(rank + 1) for rank, grade in enumerate(ideal, start=1))
    return dcg / idcg if idcg else 0.0


class RetrievalEvaluator:
    """
    Deterministic retrieval scoring — no judge involved.

    Compares the ids a retriever returned (in rank order) with the ids that
    should have been found, and reports hit@k, recall@k, precision@k,
    reciprocal rank and nDCG@k as separate ``EvalScore`` dimensions.

    The run passes when recall@k reaches ``min_recall`` (default: at least one
    relevant item found). The other dimensions always pass; they are there to
    be averaged and tracked, not to gate.

    ``relevant`` is a list of ids, or a mapping of id to relevance grade for
    nDCG. ``match`` decides whether a retrieved id counts as a relevant one.
    """

    def __init__(
        self,
        k: int = 10,
        *,
        match: Match = _exact,
        min_recall: float | None = None,
    ) -> None:
        if k < 1:
            raise ValueError("k must be at least 1.")
        self.k = k
        self.match = match
        self.min_recall = min_recall

    def score(
        self,
        question: str,
        retrieved: Sequence[str],
        relevant: Sequence[str] | Mapping[str, float],
    ) -> EvalResult:
        grades = _grades(relevant)
        if not grades:
            raise ValueError("RetrievalEvaluator requires at least one relevant id.")
        k, match = self.k, self.match
        credited = _credit(retrieved, grades, k, match)
        recall = len(credited) / len(grades)
        needed = self.min_recall if self.min_recall is not None else 1 / len(grades)
        found = [key for _, key, _ in credited]
        missing = [key for key in grades if key not in found]
        meta: dict[str, Any] = {
            "evaluator": "RetrievalEvaluator",
            "evaluator_version": EVALUATOR_VERSION,
            "k": k,
            "retrieved": list(retrieved[:k]),
            "found": found,
            "missing": missing,
        }
        rr = reciprocal_rank(retrieved, grades, k, match=match)
        values = {
            f"hit@{k}": hit_at_k(retrieved, grades, k, match=match),
            f"recall@{k}": recall,
            f"precision@{k}": precision_at_k(retrieved, grades, k, match=match),
            "reciprocal_rank": rr,
            f"ndcg@{k}": ndcg_at_k(retrieved, grades, k, match=match),
        }
        scores = [
            EvalScore(
                dimension=name,
                passed=recall >= needed - 1e-9 if name.startswith("recall@") else True,
                score=value,
                reason=(
                    f"found {len(found)}/{len(grades)} relevant in top {k}; "
                    f"first at rank {round(1 / rr) if rr else 'none'}; missing {missing}"
                ),
                metadata=meta,
            )
            for name, value in values.items()
        ]
        return EvalResult(question=question, answer="", scores=scores)

    async def evaluate(
        self,
        question: str,
        answer: str = "",
        *,
        context: str | None = None,
        reference: str | None = None,
        tool_calls: list[str] | None = None,
        expected_tools: list[str] | None = None,
        expected_tool_calls: list[dict[str, Any]] | None = None,
        actual_tool_calls: list[dict[str, Any]] | None = None,
        retrieved_ids: Sequence[str] | None = None,
        relevant_ids: Sequence[str] | Mapping[str, float] | None = None,
    ) -> EvalResult:
        """The ``Evaluator`` shape, for runners: pass ``retrieved_ids`` and
        ``relevant_ids``. Calling ``score`` directly is simpler."""
        if retrieved_ids is None or relevant_ids is None:
            raise ValueError(
                "RetrievalEvaluator requires retrieved_ids and relevant_ids."
            )
        result = self.score(question, retrieved_ids, relevant_ids)
        return EvalResult(question=question, answer=answer, scores=result.scores)


def mean_scores(results: Sequence[EvalResult]) -> dict[str, float]:
    """Average each dimension over many results, e.g. reciprocal_rank -> MRR."""
    totals: dict[str, list[float]] = {}
    for result in results:
        for score in result.scores:
            totals.setdefault(score.dimension, []).append(score.score)
    return {name: sum(values) / len(values) for name, values in totals.items()}
