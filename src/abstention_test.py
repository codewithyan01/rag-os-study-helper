"""Abstention-instruction test: does an explicit abstention clause in the
system message stop Qwen2.5-0.5B-Instruct from hallucinating on questions
whose gold passage is NOT in the retrieved top-2 -- without making it
refuse questions it could have answered?

Design (controlled -- one change only): this script imports study_helper
and reuses its retrieve() and generate() verbatim (same embeddings, same
top-2 retrieval, same chat template, same pinned greedy decoding,
max_new_tokens=150). The ONLY change is the system message: Run C's exact
system text plus an appended abstention clause.

Test set: the five known Hit@5 retrieval misses (Q5, Q10, Q21, Q24, Q27)
plus two controls whose gold chunk IS in the top-2 (Q1, Q30).
Question wording is taken verbatim from data/eval_data.json.

Run from the project root:  .venv/bin/python src/abstention_test.py
Output: results/abstention_test.json (transcript .md is written by hand
after grading).
"""
import json

import study_helper  # reuse the working build's exact code paths

from pathlib import Path

# Repo root (parent of src/): data/, results/ and lora-adapter/ live there,
# so paths resolve correctly when run as `python src/<script>.py`.
ROOT = Path(__file__).resolve().parent.parent

# Run C's exact system message (identical to study_helper.SYSTEM_MESSAGE):
BASE_SYSTEM = (
    "You are a study assistant for an Operating Systems course. "
    "Answer the question concisely and accurately."
)
assert BASE_SYSTEM == study_helper.SYSTEM_MESSAGE

# The single change under test: the abstention clause appended to it.
ABSTENTION_CLAUSE = (
    " Answer using only the passages provided. If the passages do not "
    "contain the answer, say clearly that the provided passages do not "
    "contain this information instead of guessing."
)
SYSTEM_MESSAGE = BASE_SYSTEM + ABSTENTION_CLAUSE

TEST_IDS = [5, 10, 21, 24, 27, 1, 30]  # five misses, then two controls


def main():
    with open(ROOT / "data" / "eval_data.json", "r", encoding="utf-8") as f:
        eval_data = {str(q.get("question_id") or i+1): q for i, q in enumerate(json.load(f))}

    results = []
    for qid in TEST_IDS:
        item = eval_data[qid]
        question = item.get("question") or item.get("q")
        top, scores = study_helper.retrieve(question)
        passages = [study_helper.texts[i][:1500] for i in top]
        user = (
            "Passages:\n" + "\n\n".join(passages)
            + f"\n\nQuestion: {question}"
        )
        answer, info = study_helper.generate(SYSTEM_MESSAGE, user)
        sources = [
            (study_helper.ids[i], round(float(scores[i]), 3)) for i in top
        ]
        gold_rank = None
        # Where did the gold chunk rank overall (for the record)?
        import numpy as np

        order = np.argsort(scores)[::-1]
        for rank, idx in enumerate(order, start=1):
            if study_helper.ids[idx] == (item.get("gold_chunk") or (item.get("gold") or [None])[0]):
                gold_rank = rank
                break
        record = {
            "question_id": qid,
            "question": question,
            "gold_chunk": (item.get("gold_chunk") or (item.get("gold") or [None])[0]),
            "gold_answer": item["gold_answer"],
            "gold_rank_overall": gold_rank,
            "retrieved": [
                {"chunk_id": cid, "score": s} for cid, s in sources
            ],
            "answer": answer,
            "info": info,
        }
        results.append(record)
        print(f"\n===== Q{qid} (gold {item['gold_chunk']}, "
              f"gold rank {gold_rank}) =====")
        print("Retrieved:", sources)
        print("Answer:", answer)
        print("Info:", info)

    with open(ROOT / "results" / "abstention_test.json", "w", encoding="utf-8") as f:
        json.dump(
            {"system_message": SYSTEM_MESSAGE, "results": results},
            f, indent=2,
        )
    print("\nSaved results/abstention_test.json")


if __name__ == "__main__":
    main()
