"""Build step 5: answer one question end to end (retrieve + generate).

Retrieves the top-2 passages for the typed question, truncates each to
1,500 characters, stitches instruction + passages + question into one
prompt, and generates an answer with distilgpt2 (greedy decoding,
max_new_tokens=60).
"""
import json

import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

from pathlib import Path

# Repo root (parent of src/): data/, results/ and lora-adapter/ live there,
# so paths resolve correctly when run as `python src/<script>.py`.
ROOT = Path(__file__).resolve().parent.parent

with open(ROOT / "data" / "module1_chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)
ids = [c["chunk_id"] for c in chunks]
texts = [c["text"] for c in chunks]

embeddings = np.load(ROOT / "data" / "passage_embeddings.npy")

retriever = SentenceTransformer("all-MiniLM-L6-v2")

question = input("Type your question: ")
q_vec = retriever.encode([question], normalize_embeddings=True)[0]
scores = embeddings @ q_vec
top = np.argsort(scores)[::-1][:2]

passages = [texts[i][:1500] for i in top]
prompt = (
    "Answer the question using only the passages below.\n\n"
    "Passages:\n"
    + "\n\n".join(passages)
    + f"\n\nQuestion: {question}\nAnswer:"
)

tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
model = AutoModelForCausalLM.from_pretrained("distilgpt2")

inputs = tokenizer(prompt, return_tensors="pt")
print("Prompt length (tokens):", inputs["input_ids"].shape[1])

output = model.generate(
    **inputs,
    max_new_tokens=60,
    do_sample=False,
)
answer = tokenizer.decode(
    output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
)
print("\nAnswer:")
print(answer.strip())
