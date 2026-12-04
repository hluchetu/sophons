from __future__ import annotations

import math

import pytest

from sophons.evals import (
    RetrievalEvaluator,
    hit_at_k,
    mean_scores,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

RETRIEVED = ["billing.md#1", "auth.md#4", "faq.md#2", "auth.md#7"]


def test_basic_metrics() -> None:
    relevant = ["auth.md#4", "auth.md#9"]
    assert hit_at_k(RETRIEVED, relevant, 2) == 1.0
    assert hit_at_k(RETRIEVED, relevant, 1) == 0.0
    assert recall_at_k(RETRIEVED, relevant, 4) == 0.5
    assert precision_at_k(RETRIEVED, relevant, 4) == 0.25
    assert reciprocal_rank(RETRIEVED, relevant) == 0.5
    assert reciprocal_rank(RETRIEVED, ["missing"]) == 0.0


def test_precision_uses_returned_count_when_short() -> None:
    assert precision_at_k(["a"], ["a"], 10) == 1.0
    assert precision_at_k([], ["a"], 10) == 0.0


def test_match_lets_one_entry_stand_for_many() -> None:
    same_file = lambda got, want: got.split("#")[0] == want  # noqa: E731
    assert recall_at_k(RETRIEVED, ["auth.md"], 4, match=same_file) == 1.0
    assert precision_at_k(RETRIEVED, ["auth.md"], 4, match=same_file) == 0.5
    assert reciprocal_rank(RETRIEVED, ["auth.md"], match=same_file) == 0.5


def test_each_relevant_item_is_credited_once() -> None:
    same_file = lambda got, want: got.split("#")[0] == want  # noqa: E731
    # Two auth.md chunks do not count as two relevant items.
    assert recall_at_k(RETRIEVED, ["auth.md", "faq.md"], 4, match=same_file) == 1.0
    assert ndcg_at_k(["a#1", "a#2"], ["a"], 2, match=same_file) == pytest.approx(1.0)


def test_ndcg_graded() -> None:
    graded = {"a": 3, "b": 1}
    assert ndcg_at_k(["a", "b"], graded, 2) == pytest.approx(1.0)
    swapped = (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3))
    assert ndcg_at_k(["b", "a"], graded, 2) == pytest.approx(swapped)
    assert ndcg_at_k(["x"], graded, 2) == 0.0


def test_evaluator_scores_and_pass_rule() -> None:
    result = RetrievalEvaluator(k=4).score("q", RETRIEVED, ["auth.md#4", "auth.md#9"])
    by_name = {s.dimension: s for s in result.scores}
    assert set(by_name) == {
        "hit@4",
        "recall@4",
        "precision@4",
        "reciprocal_rank",
        "ndcg@4",
    }
    assert by_name["recall@4"].score == 0.5
    assert result.passed  # one of two found meets the default bar
    assert by_name["recall@4"].metadata["missing"] == ["auth.md#9"]

    strict = RetrievalEvaluator(k=4, min_recall=1.0).score(
        "q", RETRIEVED, ["auth.md#4", "auth.md#9"]
    )
    assert not strict.passed

    miss = RetrievalEvaluator(k=1).score("q", RETRIEVED, ["auth.md#4"])
    assert not miss.passed


def test_evaluator_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        RetrievalEvaluator(k=0)
    with pytest.raises(ValueError):
        RetrievalEvaluator().score("q", RETRIEVED, [])


@pytest.mark.asyncio
async def test_evaluate_protocol_shape() -> None:
    evaluator = RetrievalEvaluator(k=2)
    result = await evaluator.evaluate(
        "q", retrieved_ids=RETRIEVED, relevant_ids=["auth.md#4"]
    )
    assert result.passed
    with pytest.raises(ValueError):
        await evaluator.evaluate("q")


def test_mean_scores_gives_mrr() -> None:
    evaluator = RetrievalEvaluator(k=4)
    results = [
        evaluator.score("q1", RETRIEVED, ["billing.md#1"]),
        evaluator.score("q2", RETRIEVED, ["auth.md#4"]),
    ]
    assert mean_scores(results)["reciprocal_rank"] == pytest.approx(0.75)
