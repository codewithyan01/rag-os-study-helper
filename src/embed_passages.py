"""Build step 2: embed all passages and save the embedding table.

Reads data/module1_chunks.json, encodes each passage's text with
all-MiniLM-L6-v2 (embeddings normalised to unit length), and saves the
(20, 384) table to data/passage_embeddings.npy.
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

texts = [c["text"] for c in chunks]
ids = [c["chunk_id"] for c in chunks]

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(texts, normalize_embeddings=True)

print("Embedding shape:", embeddings.shape)
np.save(ROOT / "data" / "passage_embeddings.npy", embeddings)
print("Saved data/passage_embeddings.npy")
