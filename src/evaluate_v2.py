"""RAG v2 retrieval: embed 72 small chunks, score Hit@1/2/5
against the same 30 gold labels (via parent_id)."""
import json, numpy as np
from sentence_transformers import SentenceTransformer

from pathlib import Path

# Repo root (parent of src/): data/, results/ and lora-adapter/ live there,
# so paths resolve correctly when run as `python src/<script>.py`.
ROOT = Path(__file__).resolve().parent.parent

chunks = json.load(open(ROOT / "data" / "chunks_v2.json", encoding="utf-8"))
eval_data = json.load(open(ROOT / "data" / "eval_data.json", encoding="utf-8"))

model = SentenceTransformer("all-MiniLM-L6-v2")
chunk_emb = model.encode([c["text"] for c in chunks],
                         normalize_embeddings=True)
np.save(ROOT / "data" / "chunk_embeddings_v2.npy", chunk_emb)
print("embeddings:", chunk_emb.shape)

hits = {1: 0, 2: 0, 5: 0}
for item in eval_data:
    question = item.get("question") or item.get("q")
    gold = item.get("gold_chunk") or item["gold"][0]
    q_emb = model.encode([question], normalize_embeddings=True)[0]
    scores = chunk_emb @ q_emb
    ranked = np.argsort(scores)[::-1]
    parents = [chunks[i]["parent_id"] for i in ranked]
    for k in hits:
        if gold in parents[:k]:
            hits[k] += 1
    print(question[:55], "| gold", gold, "| top2",
          [chunks[i]["chunk_id"] for i in ranked[:2]])

n = len(eval_data)
for k in hits:
    print(f"Hit@{k}: {hits[k]}/{n} ({hits[k]/n:.0%})")
    