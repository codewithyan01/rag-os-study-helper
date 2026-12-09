# Evaluation Results — Summary

Distilled from the full experiment report (`REPORT.md` in the experiment workspace).
Full per-answer records were produced during the experiments (`runA_original.json`,
`runB_guard.json`, `runC_qwen.json`, `runD_qwen_guard.json`, `grades.json`,
`abstention_test.md`); the headline tables are reproduced here.

Grading rubric (unchanged across all runs): **fully grounded** = all key facts correct
and from the notes; **partly grounded** = some correct content from the notes;
**failed** = wrong, looped, or off-topic.

Environment for Runs A–D: Python 3.12, torch 2.15.0+cpu, transformers 5.27.0,
sentence-transformers 6.3.0, numpy 2.5.5, CPU only. The LOQ original run used
transformers 5.26.0; Run A reproduced its grades exactly.

## Retrieval (all-MiniLM-L6-v2, normalised embeddings, cosine via dot product)

| Metric | Result |
|---|---|
| Hit@1 | 19/30 (63%) |
| Hit@5 | 25/30 (83%) |
| Embedding table | (20, 384) — `passage_embeddings.npy`, 30,848 bytes |

Hit@5 misses: Q5, Q10, Q21, Q24, Q27 — definition/comparison questions whose
vocabulary is spread across neighbouring chunks.

## Generation — all runs (30 questions × RAG / no-passage baseline)

| Condition | LOQ original | Run A — distilgpt2 | Run B — + guard | Run C — Qwen swap | Run D — Qwen + guard |
|---|---|---|---|---|---|
| RAG fully grounded | 0/30 | 0/30 | 0/30 | **2/30** (Q1, Q22) | 0/30 |
| RAG partly grounded | 3/30 | 3/30 | 0/30 | **15/30** | 15/30 |
| RAG failed | 27/30 | 27/30 | 30/30 | **13/30** | 15/30 |
| Baseline fully grounded | 0/30 | 0/30 | 0/30 | 0/30 | 0/30 |
| Baseline partly grounded | 0/30 | 0/30 | 0/30 | 7/30 | 10/30 |
| Baseline failed | 30/30 | 30/30 | 30/30 | 23/30 | 20/30 |

Runs A–D used identical decoding (greedy, `do_sample=False`) and an identical
60-token budget. Run B added `repetition_penalty=1.2` + `no_repeat_ngram_size=3`
to distilgpt2. Run C swapped the generator to Qwen2.5-0.5B-Instruct with
chat-template prompts (identical system message in both conditions; retrieval
untouched) and pinned `repetition_penalty=1.0` to cancel Qwen's shipped 1.1
default. Run D = Run C + the Run B guard settings.

## Repetition, truncation, speed

| Measure | Run A | Run B | Run C | Run D |
|---|---|---|---|---|
| RAG mean repeated-trigram ratio | 0.63 | 0.00 | 0.025 | 0.002 |
| Baseline mean repeated-trigram ratio | 0.71 | 0.00 | 0.033 | 0.001 |
| Answers with >25% repeated trigrams | 58/60 | 0/60 | 1/60 | 0/60 |
| Answers hitting the 60-token cap | 60/60 | 60/60 | 47/60 | 58/60 |
| Avg generation time per answer (experiment CPU) | ~7 s | ~7 s | 13.9 s | 15.1 s |

## Abstention test (working-build settings, 150-token budget)

System message = Run C text + a clause instructing the model to answer only from
the passages and to say so when the passages do not contain the answer.
Test set: the five Hit@5 misses + two controls (Q1, Q30).

| Q | Verdict |
|---|---|
| Q5 (time sharing vs multiprogramming) | Hallucinated anyway |
| Q10 (message passing vs shared memory) | Hallucinated anyway |
| Q21 (benefits of multithreading) | Mixed — 2 of 4 benefits loosely echo the notes, rest invented |
| Q24 (CPU–I/O burst cycle) | Hallucinated anyway |
| Q27 (convoy effect) | Hallucinated anyway — a different invented definition than the no-clause run |
| Q1 (control) | Answered normally — fully grounded, no over-abstention |
| Q30 (control) | Answered normally — starvation correct, solution invented (no "aging") |

Clean abstentions: **0/5**. The clause neither helped nor hurt; it was ignored
where it mattered.

## Working build verification (`study_helper.py`, 150-token budget)

| Question | Retrieved | Outcome |
|---|---|---|
| Q1 — four components of a computer system | M1-C001 (0.485), M1-C002 (0.433) | Fully grounded; stopped naturally at 32 tokens |
| Q27 — convoy effect in FCFS | M1-C019 (0.457), M1-C017 (0.442) | **Wrong** — gold chunk M1-C016 not retrieved (known Hit@5 miss); definition invented |
| Q30 — starvation and its solution | M1-C018 (0.658), M1-C019 (0.572) | Half right — starvation stated correctly; solution never names **aging** |

All three answers stopped naturally on the model's end-of-turn token; none hit
the 150-token cap.
