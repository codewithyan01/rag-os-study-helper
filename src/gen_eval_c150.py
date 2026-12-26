"""Run C150: plain Qwen + v1 retrieval/truncation, max_new_tokens=150.
Identical to Run C except token budget 60 -> 150, matching Runs E/F/G."""
import json, torch, numpy as np, os
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
SYSTEM = ("You are a study assistant for an Operating Systems course. "
          "Answer the question concisely and accurately.")
passages = json.load(open("data/module1_chunks.json", encoding="utf-8"))
emb = np.load("data/passage_embeddings.npy")
emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
eval_qs = json.load(open("data/eval_data.json", encoding="utf-8"))
embedder = SentenceTransformer("all-MiniLM-L6-v2")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", torch_dtype=torch.float32)
model.eval()
results = []
for item in eval_qs:
    q = item.get("question") or item.get("q")
    q_emb = embedder.encode([q], normalize_embeddings=True)[0]
    scores = emb @ q_emb
    top = np.argsort(scores)[::-1][:2]
    texts = [passages[j]["text"][:1500] for j in top]
    user = "Passages:\n" + "\n\n".join(texts) + f"\n\nQuestion: {q}"
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=150, do_sample=False,
                             repetition_penalty=1.0, pad_token_id=tokenizer.eos_token_id)
    answer = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    results.append({"question": q, "answer": answer,
                    "sources": [passages[j].get("chunk_id") for j in top]})
    print(q[:50], "->", answer[:60], flush=True)
os.makedirs("results", exist_ok=True)
json.dump(results, open("results/runC150_qwen.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("saved", len(results))
