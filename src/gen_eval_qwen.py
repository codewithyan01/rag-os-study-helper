"""Step 2 experiment: swap the generator distilgpt2 -> Qwen2.5-0.5B-Instruct.

Same controlled design as gen_eval.py (Run A): all 30 questions answered
twice (RAG = top-2 retrieved passages + question; baseline = question
alone), greedy decoding, max_new_tokens=60. The ONLY change vs Run A is
the generator and its native prompt format: Qwen is a chat model, so
prompts are built with tokenizer.apply_chat_template -- a system message
(identical in both conditions) plus a user message.

Usage: python gen_eval_qwen.py <output_path> [--guard]
       --guard adds repetition_penalty=1.2 and no_repeat_ngram_size=3
       (Run D); without it the run is the clean swap (Run C).
"""
import json
import sys
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

from pathlib import Path

# Repo root (parent of src/): data/, results/ and lora-adapter/ live there,
# so paths resolve correctly when run as `python src/<script>.py`.
ROOT = Path(__file__).resolve().parent.parent

args = [a for a in sys.argv[1:] if not a.startswith("--")]
GUARD = "--guard" in sys.argv
OUTPUT = args[0] if args else ROOT / "results" / "runC_qwen.json"

SYSTEM_MESSAGE = (
    "You are a study assistant for an Operating Systems course. "
    "Answer the question concisely and accurately."
)

with open(ROOT / "data" / "module1_chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)
texts = [c["text"] for c in chunks]

embeddings = np.load(ROOT / "data" / "passage_embeddings.npy")

with open(ROOT / "data" / "eval_data.json", "r", encoding="utf-8") as f:
    eval_data = json.load(f)

retriever = SentenceTransformer("all-MiniLM-L6-v2")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model.eval()

# Tokens that count as "the model ended its turn": the chat end-of-turn
# marker <|im_end|> and the plain end-of-text marker <|endoftext|>.
EOS_IDS = {151645, 151643}


def generate(system, user):
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt_text, return_tensors="pt")
    prompt_len = inputs["input_ids"].shape[1]
    # NOTE: Qwen's shipped generation_config carries its own defaults
    # (do_sample=True, temperature 0.7, repetition_penalty=1.1). We pin
    # every one of them explicitly so the ONLY difference vs Run A is
    # the generator + prompt format: greedy decoding, and in Run C a
    # repetition_penalty of exactly 1.0 (= no penalty at all).
    gen_kwargs = dict(
        max_new_tokens=60,
        do_sample=False,
        repetition_penalty=1.2 if GUARD else 1.0,
    )
    if GUARD:
        gen_kwargs.update(no_repeat_ngram_size=3)
    start = time.time()
    with torch.inference_mode():
        output = model.generate(**inputs, **gen_kwargs)
    elapsed = time.time() - start
    new_tokens = output[0][prompt_len:]
    hit_cap = not (
        len(new_tokens) < 60 or int(new_tokens[-1]) in EOS_IDS
    )
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return answer, {
        "prompt_text": prompt_text,
        "n_new_tokens": len(new_tokens),
        "hit_token_cap": hit_cap,
        "seconds": round(elapsed, 2),
    }


def rag_user_content(question):
    q_vec = retriever.encode([question], normalize_embeddings=True)[0]
    scores = embeddings @ q_vec
    top = np.argsort(scores)[::-1][:2]
    passages = [texts[i][:1500] for i in top]
    return "Passages:\n" + "\n\n".join(passages) + f"\n\nQuestion: {question}"


results = []
for item in eval_data:
    q = item.get("question") or item.get("q")
    rag_answer, rag_meta = generate(SYSTEM_MESSAGE, rag_user_content(q))
    base_answer, base_meta = generate(SYSTEM_MESSAGE, q)
    results.append(
        {
            "question_id": item.get("question_id"),
            "question": q,
            "gold_chunk": item.get("gold_chunk") or (item.get("gold") or [None])[0],
            "gold_answer": item["gold_answer"],
            "rag_answer": rag_answer,
            "baseline_answer": base_answer,
            "rag_meta": rag_meta,
            "baseline_meta": base_meta,
        }
    )
    print("question done", flush=True)

with open(OUTPUT, "w", encoding="utf-8") as f:
    json.dump(
        {"system_message": SYSTEM_MESSAGE, "guard": GUARD, "items": results},
        f,
        indent=2,
        ensure_ascii=False,
    )
print("Saved", OUTPUT)
