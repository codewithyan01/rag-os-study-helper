"""Measure Qwen on the held-out set. Run BEFORE and AFTER LoRA training.

Usage: python src/evaluate_heldout.py before   (or: after)
Writes answers to results/heldout_<label>.json for grading.
"""
import json, sys, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

from pathlib import Path

# Repo root (parent of src/): data/, results/ and lora-adapter/ live there,
# so paths resolve correctly when run as `python src/<script>.py`.
ROOT = Path(__file__).resolve().parent.parent

label = sys.argv[1]  # "before" or "after"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
if label == "after":
    model = PeftModel.from_pretrained(model, str(ROOT / "lora-adapter"))
model.eval()

rows = [json.loads(line) for line in open(ROOT / "data" / "heldout.jsonl", encoding="utf-8")]
results = []
for i, row in enumerate(rows, 1):
    prompt = tokenizer.apply_chat_template(
        row["messages"][:2], tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=150, do_sample=False,
                             repetition_penalty=1.0,
                             pad_token_id=tokenizer.eos_token_id)
    answer = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                              skip_special_tokens=True).strip()
    results.append({"kind": row["meta"]["kind"],
                    "question": row["messages"][1]["content"].split("Question: ")[-1],
                    "ideal": row["messages"][2]["content"],
                    "answer": answer})
    print(i, row["meta"]["kind"], "->", answer[:80].replace("\n", " "))

import os
os.makedirs(ROOT / "results", exist_ok=True)
json.dump(results, open(ROOT / "results" / f"heldout_{label}.json", "w"), indent=1)
print("saved", ROOT / "results" / f"heldout_{label}.json")