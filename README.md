# RAG-based OS Study Helper

A retrieval-augmented generation (RAG) system built over 61 pages of Operating Systems Module 1 notes. The notes are split into 20 passages; a question is matched against the passages by embedding similarity, and the top passages are handed to a small language model, which answers from them. The project includes a full evaluation harness — 30 questions with known source passages — and a controlled series of generator experiments. Its findings are diagnostic and measured one variable at a time: swapping the generator (distilgpt2 → Qwen2.5-0.5B-Instruct) raised grounded answers 3/30 → 17/30; a later review found silent truncation in both the embedding and prompt stages, and re-chunking raised retrieval Hit@1 19/30 → 30/30 and grounded answers to 26/30 (token-matched v1 baseline 18/30); LoRA fine-tuning then taught refusal behaviour (held-out 0/4 → 4/4). Full v2/LoRA report: `docs/LORA_RAG_V2_REPORT.md`.

## Architecture

```
Operating Systems Module 1 notes (61 pages)
        |
        v
data/module1_chunks.json      20 passages: chunk_id, section, text
        |
        v
src/embed_passages.py             all-MiniLM-L6-v2, normalised embeddings
        |                     -> data/passage_embeddings.npy  (20 x 384)
        |
        +----------------------+----------------------+
        v                      v                      v
src/retrieve.py             src/evaluate.py            src/study_helper.py
one question ->         all 30 questions ->      interactive Q&A:
top-5 passages          Hit@1 / Hit@5            top-2 passages ->
                                                 Qwen2.5-0.5B-Instruct
                                                 -> answer + sources

Evaluation harnesses:  src/gen_eval.py        distilgpt2, 30 questions x (RAG | baseline)
                       src/gen_eval_qwen.py   Qwen swap (Run C) and Qwen + guard (Run D, --guard)
                       src/abstention_test.py behaviour when retrieval misses
```

- **Embed** — `src/embed_passages.py` encodes each passage once with `all-MiniLM-L6-v2` (normalised 384-dimensional vectors) and saves the table to disk.
- **Retrieve** — a question is encoded with the same model; scores are the dot products against the passage table (cosine similarity, since both sides are normalised); the highest-scoring passages are selected.
- **Generate** — the selected passages and the question are given to the generator. The original build used distilgpt2 with a stitched plain-text prompt; the working tool uses Qwen2.5-0.5B-Instruct with chat-template prompts.

## Repository structure

```
study_helper_v2.py   the current tool (v2 chunks + LoRA adapter), run from repo root
src/                 pipeline and experiment scripts (run as python src/<script>.py)
data/                passages, chunks, embeddings, evaluation set, LoRA dataset
results/             graded run outputs (Runs A-G, held-out before/after)
docs/                experiment report (LORA_RAG_V2_REPORT.md)
```

## How to run

Requires Python 3.12. Models (`all-MiniLM-L6-v2`, `distilgpt2`, `Qwen/Qwen2.5-0.5B-Instruct`) are downloaded from the Hugging Face Hub on first use.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/embed_passages.py         # once: builds data/passage_embeddings.npy
                                 # (a prebuilt copy is already in data/)

python study_helper_v2.py       # interactive Q&A, v2 chunks + LoRA adapter (needs lora-adapter/)
python src/study_helper.py      # interactive Q&A over the notes (v1 build)
python src/retrieve.py               # single-question retrieval demo (top 5)
python src/evaluate.py               # retrieval evaluation: Hit@1 / Hit@5

python src/gen_eval.py               # generation evaluation, distilgpt2 (Run A; Run B = this script
                                 # + the two guard lines documented in results/RESULTS.md)
python src/gen_eval_qwen.py          # generation evaluation, Qwen swap (Run C)
python src/gen_eval_qwen.py --guard  # Qwen + repetition guard (Run D)
python src/abstention_test.py        # abstention-clause test on the retrieval misses
```

`src/study_helper.py` is the working tool: type a question, and it prints the answer together with the source passage ids and retrieval scores it used. `quit` or an empty line exits.

## Evaluation — retrieval

Measured over the 30-question set, each question labelled with the passage that contains its answer (`data/eval_data.json`):

| Metric | Result |
|---|---|
| Hit@1 | 19/30 (63%) |
| Hit@5 | 25/30 (83%) |

The five Hit@5 misses (Q5, Q10, Q21, Q24, Q27) share one pattern: they are definition/comparison questions whose vocabulary is spread across neighbouring chunks, so adjacent passages score higher than the passage that actually contains the answer.

## Evaluation — generation

Each run answered all 30 questions twice — with the top-2 retrieved passages (RAG) and with the question alone (baseline) — graded against the notes as fully grounded / partly grounded / failed. Decoding (greedy) and the 60-token budget were held identical across runs; only the named variable changed. Full tables: `results/RESULTS.md`.

| Run | Change | RAG fully / partly / failed | Baseline fully / partly / failed |
|---|---|---|---|
| LOQ original | distilgpt2 | 0 / 3 / 27 | 0 / 0 / 30 |
| Run A | reproduction of the original | 0 / 3 / 27 | 0 / 0 / 30 |
| Run B | + repetition guard (`repetition_penalty=1.2`, `no_repeat_ngram_size=3`) | 0 / 0 / 30 | 0 / 0 / 30 |
| Run C | generator swapped to Qwen2.5-0.5B-Instruct | **2 / 15 / 13** | 0 / 7 / 23 |
| Run D | Qwen + the same guard | 0 / 15 / 15 | 0 / 10 / 20 |

The abstention test (working-build settings) added a system-message clause — answer only from the passages, and say so when they do not contain the answer — and ran it on the five retrieval misses plus two controls: **0/5 clean abstentions**; four misses hallucinated anyway, one was mixed, and both controls answered normally.

## Findings

- **The generator was the bottleneck, not retrieval.** Retrieval put the right passage in the top 5 for 83% of questions throughout; with distilgpt2, almost none of that reached the answers. Once the generator could read the passages, RAG's edge over the no-passage baseline widened from +3 to +10 answers.
- **Repetition loops were a symptom, not the disease.** The guard eliminated looping entirely (mean repeated-trigram ratio 0.63 → 0.00; answers with heavy repetition 58/60 → 0/60) yet grounded answers fell 3 → 0: distilgpt2's partial credit had come from looped text that happened to repeat gold sentences. Without loops, it drifted fluently off-topic instead. Qwen barely loops with no guard at all (0.025).
- **The guard is a negative result on Qwen too.** Fully-grounded answers fell 2 → 0, because the repetition penalty also penalises tokens in the prompt, taxing the verbatim passage-copying that grounding rewards.
- **The abstention clause is a second honest negative result.** At 0.5B scale the instruction was ignored where it mattered; it neither produced abstentions on misses nor caused over-refusal on answerable questions.
- **The 60-token experiment cap hid part of Qwen's gain.** 47 of Run C's 60 answers were truncated mid-sentence; several partly-grounded grades were answers cut off on their way to full. The cap was held fixed for comparability; the working tool uses 150 tokens and its answers stop naturally.

## The working tool — `src/study_helper.py`

An interactive question-answering loop over the Module 1 notes, built on the Run C configuration: unchanged retrieval (top-2 passages, each truncated to 1,500 characters), Qwen2.5-0.5B-Instruct with chat-template prompts, greedy decoding with all generation values pinned explicitly (including `repetition_penalty=1.0`, cancelling the model's shipped 1.1 default), no repetition guard, and a 150-token answer budget. Every answer is printed with the ids and scores of the passages it was generated from.

Two named limits:

1. **Confident hallucination when retrieval misses.** When the gold passage is not in the top-2, the model invents a fluent answer from the wrong passages rather than saying the information is not there (the abstention clause did not fix this). The printed source ids are the defence: they let the user see when the sources are off-topic.
2. **0.5B capacity.** Even with the correct passage in the prompt, the model can paraphrase past the one key term that matters. (Q30's missing *aging* was originally blamed on this; v2 showed the term had been truncated out of the prompt — with the full chunk shown, the model names it.)

## Update — RAG v2 re-chunking + LoRA adapter (Dec 2026)

A code review found two silent truncations in v1: passages were cut to 1,500 characters in the generator prompt (19/20 passages exceed that; answers past the cut were never shown), and all-MiniLM-L6-v2's 256-token limit silently ignored passage tails during embedding. Retrieval had also been reported as Hit@5 (25/30) while generation used top-2 (Hit@2 21/30).

**Re-chunking** (`src/rechunk.py`): 20 passages → 72 chunks of ~180 words with section headings and parent IDs. Retrieval (`src/evaluate_v2.py`, parent-level scoring): Hit@1 19→30/30, Hit@2 21→30/30, Hit@5 25→30/30. Generation with plain Qwen, top-2 full chunks, no truncation (`src/gen_eval_v2.py`, Run E): 26/30 grounded (13 fully / 13 partly / 4 failed), up from the token-matched v1 baseline of 18/30 (Run C150).

**LoRA adapter** (`src/train_lora.py`): r=8, α=16, q/v projections, 540,672 trainable parameters (0.11% of the model), trained on 80 examples (64 answerable + 16 refusal) with 20 held out; the 30 evaluation questions were excluded from training. Held-out correct refusal rose 0/4 → 4/4; fully grounded held-out answers 7/16 → 11/16 with zero wrong. Adapter weights are not committed (binary); `src/train_lora.py` + `data/train.jsonl` reproduce them.

**2×2 on the 30 evaluation questions:** plain+v1 18/30 at matched 150-token budget (17/30 at 60), adapter+v1 17/30 with hallucinations converted to refusals (Run F), plain+v2 26/30 (Run E), adapter+v2 25/30 with zero refusals and the cleanest answers (Run G). Chunking fixed groundedness; LoRA fixed refusal behaviour. Details, caveats and limitations: `docs/LORA_RAG_V2_REPORT.md`.

## Tech stack

Python · PyTorch · Hugging Face Transformers · Sentence-Transformers · NumPy
