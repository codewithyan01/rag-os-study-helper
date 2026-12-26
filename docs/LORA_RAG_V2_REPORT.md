# RAG Study Helper: Truncation Fix + LoRA Adapter — Experiment Write-up
**Sayan Nandi, 26 December 2026**

## Summary
Two independent interventions on a RAG study helper (Qwen2.5-0.5B-Instruct over 20 Operating Systems Module 1 passages, 30 evaluation questions), each measured with one variable changed at a time:
1. **Re-chunking** passages from 400–700 words to ~180-word chunks removed two silent truncations. Retrieval Hit@1 rose 19/30 → 30/30 (parent-level scoring) and grounded answers 17/30 → 26/30.
2. **LoRA fine-tuning** (r=8, α=16, q/v projections; 540,672 trainable parameters = 0.11% of the model) on 80 examples with 20 held out taught refusal behaviour: correct "Not in the notes" on held-out unanswerable questions rose 0/4 → 4/4.

## Background: the silent truncation flaw
Review of the v1 pipeline found two silent cuts:
- Passages were truncated to 1,500 characters in the generator prompt; 19 of 20 passages exceed that, so answers past the cut were never shown to the model (e.g. "aging" for Q30 sits at character 1,701 of M1-C018; v1 blamed model capacity).
- The embedding model (all-MiniLM-L6-v2, 256-token limit) silently ignored passage tails during embedding, explaining the five Hit@5 misses.
- Retrieval was reported as Hit@5 (25/30) while generation used top-2 (Hit@2 21/30).

Relative comparisons between v1 runs remain valid (identical truncation in every run); absolute groundedness was undercounted.

## Experiment 1: re-chunking (Run E)
- 20 passages → 72 chunks (~180 words, sentence-boundary splits, section heading prepended, parent passage ID retained for gold-label scoring).
- Retrieval (same 30 questions, parent-level hits): Hit@1 19→30/30, Hit@2 21→30/30, Hit@5 25→30/30. Caveat: parent-level scoring with ~3.6 chunks per parent is more generous than v1 scoring; Hit@1 = 30/30 means the single best chunk always came from the gold passage.
- Generation (plain Qwen, top-2 full chunks, no truncation, greedy, repetition_penalty=1.0, 150-token cap — identical to Run C otherwise): ~13 fully grounded / 13 partly / 4 failed = 26/30 grounded (Run C: 2 fully / 15 partly / 13 failed = 17/30). Q30 now names aging.
- Remaining failures: Q9 (answer spread across passages wider than top-2 chunks; gold-label issue), Q12, Q13 (invented state "Dead"), Q23.

## Experiment 2: LoRA adapter
- Dataset: 100 examples from the 20 passages (4 questions/passage), 80 answerable + 20 refusal (question paired with a passage lacking the answer; target "Not in the notes."). Split 80 train (64+16) / 20 held-out (16+4). The 30 evaluation questions were excluded from training. Prompt format identical to the study helper; ideal answers grounded only in the shown passage text (verified inside the 1,500-char window).
- Training: PEFT LoRA r=8, α=16 (strength α/r=2), target q_proj/v_proj, 3 epochs, AdamW lr 1e-4, batch 1, prompt tokens masked (-100) so loss is computed only on answer tokens. Trainable 540,672 / 494,573,440 = 0.1093%. Loss 0.891 → 0.350 → 0.272. Adapter kept separate, not merged.
- Held-out before/after (identical greedy settings): refusals 0/4 → 4/4 exact; answerable fully grounded ~7/16 → 11/16, partly 7→5, wrong 2→0 (POSIX specification/implementation and IPC models both corrected; no invented claims after).

## Experiment 3: 2×2 on the 30 evaluation questions
| Generator | v1 chunks | v2 chunks |
|---|---|---|
| Plain Qwen | 18/30 grounded at matched 150-token budget (17/30 at the original 60-token cap) (Run C) | 26/30 (Run E) |
| Qwen + LoRA | 17/30, 7 refusals (Run F) | 25/30, 0 refusals (Run G) |

- Run F (adapter + v1): grounded count unchanged, but hallucinations converted to honest refusals where truncation/retrieval hid the answer; answers shorter and cleaner. Behaviour transfers to two-passage prompts despite single-passage training.
- Run G (adapter + v2): refusals collapse to 0; grounded essentially tied with plain+v2; answers cleanest of the four runs.

## Conclusions
- Chunking/truncation was the dominant groundedness factor (+9/30).
- LoRA's measurable win is refusal behaviour and conciseness, not grounded count once retrieval is fixed.
- Remaining error sources: answers spread wider than top-2 chunks (Q9), small-model reasoning slips (Q23), over-short answers.

## Limitations
- Single corpus (OS Module 1), 30 evaluation questions, one seed, greedy decoding only.
- Parent-level retrieval scoring in v2 is more generous than v1.
- Refusal training negatives are cross-topic (easy); harder same-topic negatives are future work.
- Grading is manual (fully/partly/failed rubric), single grader.
- Code drafted with AI assistance; design, experiment choices and verification by the author, who can explain each component.

## Artefacts
- Code: rechunk.py, evaluate_v2.py, gen_eval_v2.py, gen_eval_lora.py, gen_eval_v2_lora.py, train_lora.py, evaluate_heldout.py
- Data: data/chunks_v2.json, data/train.jsonl, data/heldout.jsonl
- Results: results/runE_v2_chunks.json, runF_lora_v1.json, runG_lora_v2.json, heldout_before.json, heldout_after.json

## Token-budget control (Run C150, 26 Dec 2026)

Run C originally used max_new_tokens=60 while Runs E/F/G used 150, confounding the v1→v2 comparison. Run C was re-run at 150 tokens with all else identical (plain Qwen, v1 retrieval, 1,500-char truncation): **5 fully / 13 partly / 12 failed = 18/30 grounded**, vs 17/30 at 60 tokens. The token budget accounts for +1; re-chunking accounts for the remaining +8 (18→26, Run E). Q30 still misses "aging" at 150 tokens, confirming truncation — not token budget — as the cause. Script: `src/gen_eval_c150.py`; results: `results/runC150_qwen.json`.
