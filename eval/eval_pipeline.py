"""
eval_pipeline.py — runs RAG over every row in golden_dataset.json
and writes ragas_input.json for the scorer.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).parent.parent))

from graph.rag_graph import run_rag

GOLDEN_PATH = Path("eval/golden_dataset.json")
OUTPUT_PATH = Path("eval/ragas_input.json")


def run_eval(session_id: str = "eval-run") -> None:
    golden = json.loads(GOLDEN_PATH.read_text())
    results = []

    for i, row in enumerate(golden):
        print(f"[eval] {i + 1}/{len(golden)} — {row['question'][:60]}")
        try:
            rag_result = run_rag(question=row["question"], session_id=session_id)
            results.append(
                {
                    "question": row["question"],
                    "answer": rag_result["answer"],
                    "contexts": [c["text"] for c in rag_result["chunks"]],
                    "ground_truth": row["ground_truth"],
                }
            )
        except Exception as e:
            print(f"[eval] ERROR on row {i}: {e}")
            results.append(
                {
                    "question": row["question"],
                    "answer": "",
                    "contexts": [],
                    "ground_truth": row["ground_truth"],
                }
            )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"[eval] Written {len(results)} rows → {OUTPUT_PATH}")


if __name__ == "__main__":
    run_eval()
