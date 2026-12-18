# Scoreboard

Nutrition and Food Label Assistant, Phase 2\. Two small models are trained through the same three stages (Base, continued pretraining, SFT) and tested on the same 30 questions.

## GPT-2 small (124M)

| Version | Held-out perplexity | Accuracy | Refusal accuracy | Avg. latency (s) | Notes |
| :---- | :---- | :---- | :---- | :---- | :---- |
| Small model, base | 12.29 | 0.0%  | 0.0% (0 / 4\) | 1.00 | GPT-2 small \+ 3 chat tokens. Repeats the question in all 30 answers; never stops at `<|end|>`. Graders agreed on 100% (8 / 8). Word-level perplexity 139.3. |
| \+ continued pretraining | 5.75 | 2.5%  | 0.0% (0 / 4\) | 0.98 | Best CPT pass (3 passes, learning rate 5e-5), from base\_project. Writes label-style text with wrong values. Graders agreed on 88% (7 / 8). |
| \+ SFT | 8.47 | 15.0%  | 75.0% (3 / 4\) | 0.31 | Best SFT pass, from CPT best (894 pairs). Answers in the trained format and declines 3 of 4 out-of-scope questions, but gives no correct key value. Graders agreed on 75% (6 / 8). |

All three rows come from one `score.py` run (2026-11-13, Tesla T4): the three models answered the 30 questions in the same session with the same function, so their latencies are directly comparable.

## SmolLM2-135M

| Version | Held-out perplexity | Accuracy | Refusal accuracy | Avg. latency (s) | Notes |
| :---- | :---- | :---- | :---- | :---- | :---- |
| Small model, base | 7.00 | 0.0%  | 0.0% (0 / 4\) | 3.17 | SmolLM2-135M \+ 3 project tokens. Starts nearly every answer by repeating the question; never stops at `<|end|>`. Graders agreed on 100% (8 / 8). |
| \+ continued pretraining | 3.51 | 1.7%  | 0.0% (0 / 4\) | 2.50 | Best CPT pass, from base\_project. Graders agreed on 100% (8 / 8). |
| \+ SFT | 4.55 | 20.8%  | 100.0% (4 / 4\) | 1.12 | Best SFT pass, from CPT best. Declines all 4 out-of-scope questions, but gives no correct key value. Graders agreed on 63% (5 / 8). |

All three rows come from one `score.py` run on a Tesla T4 (same session, same function).

## GPT-2 small vs SmolLM2-135M

| Stage | Accuracy (GPT-2 / SmolLM2) | Refusal accuracy | Word-level perplexity | Avg. latency (s) |
| :---- | :---- | :---- | :---- | :---- |
| Base | 0.0% / 0.0% | 0% / 0% | 139.3 / 100.0 | 1.00 / 3.17 |
| \+ continued pretraining | 2.5% / 1.7% | 0% / 0% | 31.2 / 19.5 | 0.98 / 2.50 |
| \+ SFT | 15.0% / 20.8% | 75% / 100% | 66.9 / 36.2 | 0.31 / 1.12 |

- **Accuracy:** SmolLM2 ends higher after SFT (20.8% vs 15.0%), mainly from one more correct refusal (+1 point) and higher hand grades (+0.75). With 30 questions one point is 3.3 percentage points, so the difference is small. **Neither model gets a single key value right (0 / 18 at every stage).**  
- **Perplexity:** SmolLM2 is lower at every stage on the comparable word-level measure; both drop sharply with CPT and rise again after SFT.  
- **Latency:** SmolLM2 is 2.5 to 3.6 times slower (30 layers against GPT-2's 12).

<!-- Phase 3 rows below are written by Notebooks/Phase 3 Evaluation/Code/build_scoreboard.py -->

## Phase 3 (and the Phase 2 rows it is compared with)

30 test questions (`Data/test_questions.csv`, unchanged), greedy decoding (temperature 0), at most 96 new tokens, the same scoring for every model: 18 key-value questions and 4 should-decline questions scored automatically, 8 open questions hand-graded 1 / 0.5 / 0 by two graders. Accuracy = mean score over all 30 questions (one question = 3.3 percentage points). Refusal accuracy = share of the 4 should-decline questions declined.

| Phase | Model | Method | Accuracy | Refusal accuracy | Peak GPU memory | Training time | Key values | Status |
|---|---|---|---|---|---|---|---|---|
| 2 | Small model (SmolLM2-135M), base | No training | 0.0% | 0.0% (0 / 4) | — | — | 0 / 18 | as reported in Phase 2 |
| 2 | Small model + continued pretraining | Full fine-tuning | 1.7% | 0.0% (0 / 4) | not recorded | not recorded | 0 / 18 | as reported in Phase 2 |
| 2 | Small model + continued pretraining + SFT | Full fine-tuning | 20.8% | 100.0% (4 / 4) | not recorded | not recorded | 0 / 18 | as reported in Phase 2 |
| 3 | SmolLM2-1.7B-Instruct, zero-shot | No training | 10.8% | 25.0% (1 / 4) | — | — | 1 / 18 | complete; graders agreed 7/8 |
| 3 | SmolLM2-1.7B-Instruct, 3-shot prompt | No training | 23.3% | 75.0% (3 / 4) | — | — | 2 / 18 | complete; graders agreed 8/8 |
| 3 | SmolLM2-1.7B-Instruct + SFT | LoRA (16-bit base) | 28.3% | 100.0% (4 / 4) | 4.963 GiB | 5.91 min | 1 / 18 | complete; graders agreed 7/8 |
| 3 | SmolLM2-1.7B-Instruct + SFT | QLoRA (4-bit base) | 23.3% | 100.0% (4 / 4) | 2.765 GiB | 6.94 min | 0 / 18 | complete; graders agreed 8/8 |
| 3 | SmolLM2-1.7B-Instruct + SFT | QLoRA with Unsloth | 23.3% | 100.0% (4 / 4) | 2.079 GiB | 5.01 min | 0 / 18 | complete; graders agreed 8/8 |
| 3 | Best model (LoRA), Q4_K_M GGUF on a laptop | Local deployment (Ollama) | 25.0% | 100.0% (4 / 4) | — | — | 1 / 18 | complete; graders agreed 4/8 |

- Phase 2 rows: copied exactly from the Phase 2 tables above (SmolLM2-135M, our best Phase 2 pipeline; the GPT-2 small rows are above too). Phase 2 did not record peak GPU memory or training time.
- Phase 3 training: Tesla T4, peak memory = `torch.cuda.max_memory_allocated()`, time = wall clock of the full 144-step run. Per-model results: `Notebooks/<model folder>/Results/Evaluation/`.
- Phase 3 model: `HuggingFaceTB/SmolLM2-1.7B-Instruct` (pinned revision), its own ChatML template and one system prompt.
- Laptop: 13th Gen Intel(R) Core(TM) i9-13900H, 16.8 GB RAM, GPU: NVIDIA GeForce RTX 3050 4GB Laptop GPU; Intel(R) Iris(R) Xe Graphics; GGUF 1055.6 MB; 66.36 tokens/s (Ollama generation timings).
