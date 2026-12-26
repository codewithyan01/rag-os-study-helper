"""Build step 6: generation evaluation over all 30 questions.

Each question is answered twice with distilgpt2 (greedy decoding,
max_new_tokens=60):
  * RAG condition      -- instruction + top-2 retrieved passages
                          (each truncated to 1,500 characters) + question
  * Baseline condition -- the question alone, no passages
All answers are saved as JSON for grading against the gold answers.

Usage: python gen_eval.py [output_path]
       (default output: data/generation_results.json)
"""
import json
import sys

import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

from pathlib import Path

# Repo root (parent of src/): data/, results/ and lora-adapter/ live there,
# so paths resolve correctly when run as `python src/<script>.py`.
ROOT = Path(__file__).resolve().parent.parent

OUTPUT = sys.argv[1] if len(sys.argv) > 1 else ROOT / "data" / "generation_results.json"

with open(ROOT / "data" / "module1_chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)
ids = [c["chunk_id"] for c in chunks]
texts = [c["text"] for c in chunks]

embeddings = np.load(ROOT / "data" / "passage_embeddings.npy")

with open(ROOT / "data" / "eval_data.json", "r", encoding="utf-8") as f:
    eval_data = json.load(f)

retriever = SentenceTransformer("all-MiniLM-L6-v2")
tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
model = AutoModelForCausalLM.from_pretrained("distilgpt2")


def generate(prompt):
    inputs = tokenizer(prompt, return_tensors="pt")
    output = model.generate(
        **inputs,
        max_new_tokens=60,
        do_sample=False,
    )
    return tokenizer.decode(
        output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
    ).strip()


def rag_prompt(question):
    q_vec = retriever.encode([question], normalize_embeddings=True)[0]
    scores = embeddings @ q_vec
    top = np.argsort(scores)[::-1][:2]
    passages = [texts[i][:1500] for i in top]
    return (
        "Answer the question using only the passages below.\n\n"
        "Passages:\n"
        + "\n\n".join(passages)
        + f"\n\nQuestion: {question}\nAnswer:"
    )


results = []
for item in eval_data:
    q = item["question"]
    rag_answer = generate(rag_prompt(q))
    baseline_answer = generate(f"Question: {q}\nAnswer:")
    results.append(
        {
            "question_id": item["question_id"],
            "question": q,
            "gold_chunk": item["gold_chunk"],
            "gold_answer": item["gold_answer"],
            "rag_answer": rag_answer,
            "baseline_answer": baseline_answer,
        }
    )
    print(f"Q{item['question_id']} done", flush=True)

with open(OUTPUT, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print("Saved", OUTPUT)
