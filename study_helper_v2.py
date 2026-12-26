"""OS Module 1 study helper v2: small chunks + LoRA adapter.

Retrieval: top-2 of 72 chunks (~180 words, section-headed).
Generation: Qwen2.5-0.5B-Instruct + LoRA adapter (refusal-trained),
greedy, no repetition guard. Answers print with source chunk ids.
Requires data/chunks_v2.json, data/chunk_embeddings_v2.npy
(build with src/rechunk.py + src/evaluate_v2.py) and a local lora-adapter/
folder (train with src/train_lora.py; weights are not in the repo).
Type 'quit' or an empty line to exit.
"""
import json, torch, numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

SYSTEM = ("You are a study assistant for an Operating Systems course. "
          "Answer the question concisely and accurately.")

chunks = json.load(open("data/chunks_v2.json", encoding="utf-8"))
chunk_emb = np.load("data/chunk_embeddings_v2.npy")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-0.5B-Instruct", torch_dtype=torch.float32)
model = PeftModel.from_pretrained(base, "lora-adapter")
model.eval()

def answer_question(question):
    q_emb = embedder.encode([question], normalize_embeddings=True)[0]
    scores = chunk_emb @ q_emb
    top = np.argsort(scores)[::-1][:2]
    passages = [chunks[j]["text"] for j in top]
    user = "Passages:\n" + "\n\n".join(passages) + f"\n\nQuestion: {question}"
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
    sources = [(chunks[j]["chunk_id"], round(float(scores[j]), 3))
               for j in top]
    return answer, sources

print("OS Module 1 study helper v2 -- ask a question ('quit' to exit).")
while True:
    try:
        question = input("\nYour question: ").strip()
    except EOFError:
        break
    if not question or question.lower() == "quit":
        break
    answer, sources = answer_question(question)
    print("\nAnswer:")
    print(answer)
    print("\nSources:")
    for chunk_id, score in sources:
        print(f"  {chunk_id}  score: {score}")
