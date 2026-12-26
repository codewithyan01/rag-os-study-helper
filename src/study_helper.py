"""Working build: an interactive OS Module 1 study helper (retrieve + Qwen).

Ask a question about the Operating Systems Module 1 notes and get an
answer generated from the two best-matching passages, with the source
passage ids and retrieval scores printed so you can check where the
answer came from. Type 'quit' or an empty line to exit.

This is the "working" version of the artefact, and every design choice
in it is one the experiments measured (see REPORT.md):

- Retrieval is the recipe evaluate.py scored at Hit@1 63% / Hit@5 83%:
  all-MiniLM-L6-v2 normalised embeddings, top-2 passages, each passage
  truncated to 1,500 characters.
- The generator is Qwen2.5-0.5B-Instruct -- the Step 2 swap (Run C)
  that took grounded RAG answers from 3/30 with distilgpt2 to 17/30.
- NO repetition guard: on Qwen the guard taxed the tokens of the
  prompt itself and cost the fully-grounded answers (Run D).
- max_new_tokens=150 instead of the experiments' 60: the 60-token cap
  cut 47 of Run C's 60 answers off mid-sentence. 150 gives answers
  room to finish; the model still stops early on its own end-of-turn
  token when it is done, so the bigger budget costs nothing on short
  answers.
"""
import json
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

from pathlib import Path

# Repo root (parent of src/): data/, results/ and lora-adapter/ live there,
# so paths resolve correctly when run as `python src/<script>.py`.
ROOT = Path(__file__).resolve().parent.parent

# The instruction every question is answered under -- the same system
# message Run C used, so the tool behaves like the measured run.
SYSTEM_MESSAGE = (
    "You are a study assistant for an Operating Systems course. "
    "Answer the question concisely and accurately."
)

# The answer budget: large enough for answers to finish (see docstring).
MAX_NEW_TOKENS = 150

# --- Load the notes and the embedding table saved by embed_passages.py.
with open(ROOT / "data" / "module1_chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)
ids = [c["chunk_id"] for c in chunks]
texts = [c["text"] for c in chunks]

embeddings = np.load(ROOT / "data" / "passage_embeddings.npy")

# --- Load the two models: the retriever (turns text into vectors) and
# the generator (the Qwen chat model validated in Run C).
retriever = SentenceTransformer("all-MiniLM-L6-v2")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model.eval()  # pure running mode -- no training behaviour

# Token ids that mean "the model ended its turn": <|im_end|> (the chat
# end-of-turn marker) and <|endoftext|>. Used to tell whether an answer
# finished by itself or was cut off by the token budget.
EOS_IDS = {151645, 151643}


def retrieve(question):
    """Score every passage against the question; return the top-2.

    Returns the winning row indices plus the full score array, exactly
    as retrieve.py computes them (dot product of normalised vectors =
    cosine similarity).
    """
    q_vec = retriever.encode([question], normalize_embeddings=True)[0]
    scores = embeddings @ q_vec
    top = np.argsort(scores)[::-1][:2]
    return top, scores


def generate(system, user):
    """Generate one answer from a system + user pair of chat messages."""
    # A chat model expects role-tagged messages, not one stitched
    # string; apply_chat_template renders them into Qwen's chat format
    # and add_generation_prompt=True appends the empty assistant turn
    # the model should fill.
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt_text, return_tensors="pt")
    prompt_len = inputs["input_ids"].shape[1]
    # Pin every generation setting explicitly. Qwen ships its own
    # generation_config defaults (sampling on, temperature 0.7,
    # repetition_penalty 1.1); writing the values out means the tool
    # runs exactly as Run C measured -- greedy decoding, and
    # repetition_penalty=1.0 cancels the shipped 1.1, because Run D
    # showed a penalty also taxes the passage wording in the prompt.
    start = time.time()
    with torch.inference_mode():  # no training, no gradient bookkeeping
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            repetition_penalty=1.0,
        )
    seconds = time.time() - start
    # Keep only the tokens after the prompt: that is the answer.
    new_tokens = output[0][prompt_len:]
    hit_cap = not (
        len(new_tokens) < MAX_NEW_TOKENS or int(new_tokens[-1]) in EOS_IDS
    )
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return answer, {
        "n_new_tokens": len(new_tokens),
        "hit_token_cap": hit_cap,
        "seconds": round(seconds, 2),
    }


def answer_question(question):
    """Retrieve the top-2 passages and generate an answer to one question."""
    top, scores = retrieve(question)
    passages = [texts[i][:1500] for i in top]
    # The passages + question become the user message, in the same
    # format as Run C's RAG condition; the instruction sits in the
    # system message instead of being stitched into the text.
    user = "Passages:\n" + "\n\n".join(passages) + f"\n\nQuestion: {question}"
    answer, info = generate(SYSTEM_MESSAGE, user)
    sources = [(ids[i], round(float(scores[i]), 3)) for i in top]
    return answer, sources, info


def main():
    print(
        "OS Module 1 study helper -- ask a question "
        "('quit' or an empty line to exit)."
    )
    while True:
        try:
            question = input("\nYour question: ").strip()
        except EOFError:  # input ran out (e.g. questions piped from a file)
            break
        if not question or question.lower() == "quit":
            break
        answer, sources, info = answer_question(question)
        print("\nAnswer:")
        print(answer)
        print("\nSources:")
        for chunk_id, score in sources:
            print(f"  {chunk_id}  score: {score}")


if __name__ == "__main__":
    main()
