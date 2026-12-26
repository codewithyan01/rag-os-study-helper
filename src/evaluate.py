"""Build step 4: measure retrieval quality over all 30 eval questions.

For each question in data/eval_data.json, retrieve the ranked passage
list and check where the gold chunk landed: Hit@1 counts questions
whose gold chunk ranked first; Hit@5 counts questions whose gold chunk
appeared anywhere in the top five.
"""
import json

import numpy as np
from sentence_transformers import SentenceTransformer

from pathlib import Path

# Repo root (parent of src/): data/, results/ and lora-adapter/ live there,
# so paths resolve correctly when run as `python src/<script>.py`.
ROOT = Path(__file__).resolve().parent.parent

with open(ROOT / "data" / "module1_chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)
ids = [c["chunk_id"] for c in chunks]

embeddings = np.load(ROOT / "data" / "passage_embeddings.npy")

with open(ROOT / "data" / "eval_data.json", "r", encoding="utf-8") as f:
    eval_data = json.load(f)

model = SentenceTransformer("all-MiniLM-L6-v2")

hit1 = 0
hit5 = 0
for item in eval_data:
    q_vec = model.encode([item["question"]], normalize_embeddings=True)[0]
    scores = embeddings @ q_vec
    ranked = [ids[i] for i in np.argsort(scores)[::-1]]
    if ranked[0] == item["gold_chunk"]:
        hit1 += 1
    if item["gold_chunk"] in ranked[:5]:
        hit5 += 1
    else:
        print(f"Q{item['question_id']}: gold {item['gold_chunk']} missed top 5")

n = len(eval_data)
print(f"\nHit@1: {hit1}/{n} ({hit1 / n:.0%})")
print(f"Hit@5: {hit5}/{n} ({hit5 / n:.0%})")
