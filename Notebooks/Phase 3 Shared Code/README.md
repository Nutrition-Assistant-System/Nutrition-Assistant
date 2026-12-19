# Phase 3 code guide

SmolLM2-1.7B-Instruct is fine-tuned on our 894 Phase 2 SFT pairs with LoRA (fp16 base) and QLoRA (4-bit NF4 base),
the QLoRA run is repeated with Unsloth, and the better model is merged, converted to a Q4_K_M GGUF file and run on a
laptop in Ollama. Every model is scored on the same 30 test questions with the Phase 2 scoring code. The folder map and
the commands are in the [main README](../../README.md#phase-3).

## This folder

| Path | Contents |
|---|---|
| `config.yaml` | every Phase 3 setting: model and revision, system prompt, LoRA / training / generation settings, Hugging Face repos, deployment |
| `shared/config.py` | loads `config.yaml`; `rp()` gives the place of every result file in its model folder (table `ROUTES`) |
| `shared/data.py` | messages format, ChatML encoding with assistant-only labels, split, leakage checks, few-shot choice |
| `shared/generation.py` | answers through Transformers or an OpenAI-compatible API (Ollama) |
| `shared/scoring.py`, `shared/evaluate.py` | scoring (imports the Phase 2 `scoring.py` unchanged), grade merging, metrics |
| `shared/training.py` | the training loop used by LoRA, QLoRA and Unsloth, and the cost measurements |
| `shared/hub.py`, `shared/modelfile.py`, `shared/colab.py`, `shared/plot_style.py` | Hugging Face upload and model cards, the Ollama Modelfile, Google Drive sync on Colab, figure style (Phase 2 colours) |
| `tests/` | `pytest` unit tests of the shared code |
| `requirements*.txt` | Colab, Unsloth (fresh runtime) and laptop environments |

## Design decisions

* **Model:** `HuggingFaceTB/SmolLM2-1.7B-Instruct`, pinned to revision `31b70e2e86…` for every run.
* **Prompt:** the model's own ChatML template through `apply_chat_template`, one system prompt (`config.yaml`) used in
  training, every evaluation and the Modelfile.
* **Loss masking:** labels are built per example: prompt tokens (system, user, `<|im_start|>assistant\n`) get -100,
  the answer and its `<|im_end|>` are learned, the template's trailing newline is dropped so the model learns to stop.
  SmolLM2's pad token is `<|im_end|>`; padding is masked through the labels, so the real `<|im_end|>` stays in the loss.
  Checked token by token on all 894 pairs (`Notebooks/Instruct Model/Results/Data/stage0_verification.json`, `masking_example.txt`).
* **max_length = 256:** the longest example is 197 tokens with the real tokenizer, so nothing is truncated (an
  over-long example raises an error instead of being cut).
* **Steps:** 760 pairs / batch 2 = 380 micro-batches = 48 optimizer steps per epoch (the last step accumulates 4) →
  144 steps for 3 epochs; `max_steps=144` is set explicitly so LoRA, QLoRA and Unsloth take exactly the same steps.
  Warmup = ceil(0.1 × 144) = 15 steps. Validation every 25 steps and at step 144 (a callback adds the last one).
* **Smoke test = 20 steps, not 60:** 60 steps would be 42% of the full 144-step run; 20 steps (with validation at
  steps 10 and 20) is enough to see the loss fall and the memory fit. Smoke runs go to `*_smoke` folders and are never
  reported.
* **LoRA vs QLoRA comparability:** one script, one flag. `prepare_model_for_kbit_training` is not called, so QLoRA
  keeps the same fp16 non-quantized weights, no gradient checkpointing and the same `adamw_torch` optimizer as LoRA.
  The only unavoidable difference is the NF4 storage of the frozen linear weights (dequantized to fp16 on the fly).
  Both are evaluated as trained: LoRA adapter on the fp16 base, QLoRA adapter on the NF4 base.
* **Unsloth:** same settings and the same Trainer loop; Unsloth's own loading/kernels are the difference. Dropout 0.05
  and no gradient checkpointing are kept for comparability (this can reduce Unsloth's speed-up; reported as such).
* **Deployment choice:** better of LoRA/QLoRA by accuracy, then refusal accuracy, then key values; tie → LoRA (it is
  merged into the same fp16 weights it was trained on). Until hand grades exist the choice is marked provisional and
  `build_scoreboard.py` warns if the final grades flip it.
* **Ollama:** `repeat_penalty 1.0` and `num_predict 96` make Ollama's decoding match the Transformers evaluation
  (Ollama's default repeat penalty is 1.1).
* **Hand grading:** two blind sheets (no model names, shuffled; identical answers share one grade), agreement =
  exact match of the two grades, final = agreed score or the mean of the two (Phase 2 practice).

## What has been verified (2026-12-12, CPU container, no GPU)

| Item | Status | Evidence |
|---|---|---|
| step 04 with the real SmolLM2 tokenizer: 760/134 split, 13 types in both, no leakage, masks, EOS, lengths | executed, 14/14 checks pass | `Notebooks/Instruct Model/Results/Data/stage0_verification.json` |
| step 06 estimate, 18,087,936 trainable parameters (analytic = PEFT count on the meta device) | executed | `Notebooks/LoRA/Results/Memory Estimation/memory_estimate.md` |
| Training loop: smoke run and full 144-step run (evals at 25…125 and 144, best checkpoint reloaded, adapter saved) | tested with a tiny random Llama on CPU, then run on a Colab T4 | `Results/Training/` in each model folder |
| `score.py` (Transformers and Ollama backends) with the real base model | executed | `Notebooks/Phase 3 Evaluation/Results/Pipeline Checks/` |
| GGUF conversion (F16 → Q4_K_M) and Ollama template/stop behaviour with the real base model | executed | `Notebooks/Phase 3 Evaluation/Results/Pipeline Checks/README.md` |
| Merge → GGUF → Ollama → `local_benchmark.py` with a random test adapter on the real model | tested | mechanics only, not a result |
| Grading sheets, grade collection, cost table, loss plot, scoreboard, error analysis, report PDF | tested on test fixtures | regenerated from real results when they exist |
| Unit tests | 8 passed | `python -m pytest Notebooks/Phase 3 Shared Code/tests -q` |
| LoRA / QLoRA / Unsloth GPU training, GPU evaluation, HF uploads (Colab T4), hand grades (two graders, 41 answers), laptop benchmark (Asus, Ollama) | done by the team | each model folder's `Results/`, `Results/SCOREBOARD.md` |
