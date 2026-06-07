"""
ci_eval.py — pytest assertions against Ragas threshold values.
Blocks PRs if any metric falls below its threshold.
Run: pytest eval/ci_eval.py -v
"""

import json
import pytest
from pathlib import Path

SCORES_PATH = Path("eval/scores.json")

THRESHOLDS = {
    "faithfulness": 0.80,
    "answer_relevancy": 0.75,
    "context_recall": 0.70,
}


@pytest.fixture(scope="module")
def scores():
    if not SCORES_PATH.exists():
        pytest.skip("scores.json not found — run eval_pipeline.py and ragas_scorer.py first")
    return json.loads(SCORES_PATH.read_text())


def test_faithfulness(scores):
    val = scores["faithfulness"]
    assert val >= THRESHOLDS["faithfulness"], (
        f"Faithfulness {val:.4f} is below threshold {THRESHOLDS['faithfulness']} "
        f"— possible hallucination introduced by this change"
    )


def test_answer_relevancy(scores):
    val = scores["answer_relevancy"]
    assert val >= THRESHOLDS["answer_relevancy"], (
        f"Answer relevancy {val:.4f} is below threshold {THRESHOLDS['answer_relevancy']} "
        f"— answers are going off-topic"
    )


def test_context_recall(scores):
    val = scores["context_recall"]
    assert val >= THRESHOLDS["context_recall"], (
        f"Context recall {val:.4f} is below threshold {THRESHOLDS['context_recall']} "
        f"— retrieval is missing key chunks"
    )
