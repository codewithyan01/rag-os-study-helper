"""Run F: Qwen + LoRA adapter, v1 retrieval, 30 eval questions.
Only variable vs Run C (17/30): the adapter."""
import json, torch, numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

from pathlib import Path

# Repo root (parent of src/): data/, results/ and lora-adapter/ live there,
# so paths resolve correctly when run as `python src/<script>.py`.
ROOT = Path(__file__).resolve().parent.parent

SYSTEM = ("You are a study assistant for an Operating Systems course. "
          "Answer the question concisely and accurately.")
passages = json.load(open(ROOT / "data" / "module1_chunks.json", encoding="utf-8"))
eval_data = json.load(open(ROOT / "data" / "eval_data.json", encoding="utf-8"))
emb = np.load(ROOT / "data" / "passage_embeddings.npy")
emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)

embedder = SentenceTransformer("all-MiniLM-L6-v2")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-0.5B-Instruct", torch_dtype=torch.float32)
model = PeftModel.from_pretrained(base, str(ROOT / "lora-adapter"))
model.eval()

results = []
for i, item in enumerate(eval_data, 1):
    question = item.get("question") or item.get("q")
    q_emb = embedder.encode([question], normalize_embeddings=True)[0]
    top = np.argsort(emb @ q_emb)[::-1][:2]
    texts = [passages[j]["text"][:1500] for j in top]  # Run C's cut, kept
    user = "Passages:\n" + "\n\n".join(texts) + f"\n\nQuestion: {question}"
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM},
         {"role": "user", "content": user}],
        tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=150, do_sample=False,
                             repetition_penalty=1.0,
                             pad_token_id=tokenizer.eos_token_id)
    answer = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                              skip_special_tokens=True).strip()
    results.append({"question": question,
                    "gold_answer": item.get("gold_answer"),
                    "sources": [passages[j]["chunk_id"] for j in top],
                    "answer": answer})
    print(i, "->", answer[:70].replace("\n", " "))

json.dump(results, open(ROOT / "results" / "runF_lora_v1.json", "w"), indent=1)
print("saved results/runF_lora_v1.json")
