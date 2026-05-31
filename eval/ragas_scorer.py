"""
ragas_scorer.py — scores faithfulness / answer_relevancy / context_recall
using the Ragas library. Reads ragas_input.json, writes scores.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_recall

INPUT_PATH = Path("eval/ragas_input.json")
SCORES_PATH = Path("eval/scores.json")


def score() -> dict:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"{INPUT_PATH} not found. Run eval_pipeline.py first."
        )

    rows = json.loads(INPUT_PATH.read_text())

    # Ragas requires non-empty contexts; filter out failed rows
    valid_rows = [r for r in rows if r.get("contexts") and r.get("answer")]
    if not valid_rows:
        print("[ragas] No valid rows to score.")
        scores = {"faithfulness": 0.0, "answer_relevancy": 0.0, "context_recall": 0.0}
        SCORES_PATH.write_text(json.dumps(scores, indent=2))
        return scores

    dataset = Dataset.from_list(valid_rows)
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_recall],
    )

    scores = {
        "faithfulness": round(result["faithfulness"], 4),
        "answer_relevancy": round(result["answer_relevancy"], 4),
        "context_recall": round(result["context_recall"], 4),
    }

    SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCORES_PATH.write_text(json.dumps(scores, indent=2))
    print(f"[ragas] Scores: {scores}")
    return scores


if __name__ == "__main__":
    print(score())
