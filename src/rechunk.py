"""RAG v2: split the 20 long passages into ~180-word chunks.

Each chunk keeps its parent passage id (for gold-label scoring)
and carries the section heading, so no chunk is anonymous.
"""
import json, re

from pathlib import Path

# Repo root (parent of src/): data/, results/ and lora-adapter/ live there,
# so paths resolve correctly when run as `python src/<script>.py`.
ROOT = Path(__file__).resolve().parent.parent

MAX_WORDS = 180
passages = json.load(open(ROOT / "data" / "module1_chunks.json", encoding="utf-8"))
chunks = []

for p in passages:
    sentences = re.split(r"(?<=[.!?])\s+", p["text"])
    current, count = [], 0
    part = 1
    for s in sentences:
        words = len(s.split())
        if count + words > MAX_WORDS and current:
            chunks.append({
                "chunk_id": f"{p['chunk_id']}.{part}",
                "parent_id": p["chunk_id"],
                "section": p["section"],
                "text": p["section"] + "\n" + " ".join(current),
            })
            part += 1
            current, count = [], 0
        current.append(s)
        count += words
    if current:
        chunks.append({
            "chunk_id": f"{p['chunk_id']}.{part}",
            "parent_id": p["chunk_id"],
            "section": p["section"],
            "text": p["section"] + "\n" + " ".join(current),
        })

json.dump(chunks, open(ROOT / "data" / "chunks_v2.json", "w"), indent=1)
sizes = [len(c["text"].split()) for c in chunks]
print(len(passages), "passages ->", len(chunks), "chunks")
print("words per chunk: min", min(sizes), "max", max(sizes),
      "avg", round(sum(sizes)/len(sizes)))