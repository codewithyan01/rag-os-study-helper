"""Train a LoRA adapter on data/train.jsonl. Qwen stays frozen;
only the A and B matrices learn. Adapter saved to lora-adapter/."""
import json, random, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

from pathlib import Path

# Repo root (parent of src/): data/, results/ and lora-adapter/ live there,
# so paths resolve correctly when run as `python src/<script>.py`.
ROOT = Path(__file__).resolve().parent.parent

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)

# The paper's recipe: r=8 directions, alpha=16 (strength 2),
# adapters on the attention Wq and Wv matrices only.
config = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                    lora_dropout=0.0, task_type="CAUSAL_LM")
model = get_peft_model(model, config)
model.print_trainable_parameters()

rows = [json.loads(line) for line in open(ROOT / "data" / "train.jsonl", encoding="utf-8")]

def encode(row):
    """Tokens for prompt+answer; labels hide the prompt (-100 = ignore)."""
    prompt = tokenizer.apply_chat_template(row["messages"][:2],
                                           tokenize=False, add_generation_prompt=True)
    full = prompt + row["messages"][2]["content"] + "<|im_end|>"
    ids = tokenizer(full, return_tensors="pt")["input_ids"]
    prompt_len = len(tokenizer(prompt)["input_ids"])
    labels = ids.clone()
    labels[0, :prompt_len] = -100
    return ids, labels

optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad], lr=1e-4)

for epoch in range(3):
    random.Random(epoch).shuffle(rows)
    total_loss, steps = 0.0, 0
    for row in rows:
        ids, labels = encode(row)
        loss = model(input_ids=ids, labels=labels).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_loss += loss.item(); steps += 1
    print(f"epoch {epoch+1}: average loss {total_loss/steps:.3f}")

model.save_pretrained(str(ROOT / "lora-adapter"))
print("adapter saved to lora-adapter/")