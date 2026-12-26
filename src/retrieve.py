"""Build step 3: retrieve the top-5 passages for one typed question.

Loads the saved embedding table, encodes the question with the same
model, scores every passage by dot product (cosine similarity, since
all vectors are normalised), and prints the five best-matching chunk
ids with their scores.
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

model = SentenceTransformer("all-MiniLM-L6-v2")

question = input("Type your question: ")
q_vec = model.encode([question], normalize_embeddings=True)[0]

scores = embeddings @ q_vec

top = np.argsort(scores)[::-1][:5]
print("\nTop 5 passages:")
for i in top:
    print(ids[i], "score:", round(float(scores[i]), 3))
