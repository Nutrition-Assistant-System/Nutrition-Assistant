---
title: "Nutrition and Food Label Assistant: Phase 3 Report"
subtitle: "DS493 Building LLM Systems - LoRA, QLoRA and Local Deployment"
---

Repository: github.com/Nutrition-Assistant-System/Nutrition-Assistant (Phase 3 folders under `Notebooks/`, tag `phase-3`). Hugging Face (private): `nutrition-assistant-team/nutrition-assistant-lora`, `nutrition-assistant-team/nutrition-assistant-qlora`, `nutrition-assistant-team/nutrition-assistant-gguf`.

## 1. Model choice

We fine-tuned **SmolLM2-1.7B-Instruct** (`HuggingFaceTB/SmolLM2-1.7B-Instruct`, revision `31b70e2e86`, 1,711,376,384 parameters, Apache-2.0), the brief's recommended default. It is the larger instruct sibling of our Phase 2 SmolLM2-135M, so the comparison isolates scale and method; it uses the standard ChatML template, which Ollama and llama.cpp support directly; our assistant is English-only, so Qwen3's multilingual strength is not needed; and our step 06 estimate showed that 16-bit LoRA fits a free 16 GB T4 with room to spare, which SmolLM3-3B would not guarantee. The same model and revision were used for every Phase 3 run.

## 2. Data and method

The 894 Phase 2 SFT pairs (13 types, incl. 30 refusal, 24 unknown-food and 14 missing-value pairs) were converted to the messages format with one fixed system prompt (used in training, evaluation and the Modelfile) and split per type (85/15, seed 42) into **760 training and 134 validation pairs**; all 13 types are in both. Leakage checks against the 30 test questions found 0 identical questions and 0 shared foods/products (USDA fdc_id or barcode); 8 pairs share a question template with a test question but ask about different foods. Examples are built with `apply_chat_template`; labels cover only the answer and its closing `<|im_end|>` (verified token by token on all 894 pairs with the real tokenizer). The longest example has 197 tokens, so `max_length=256` truncates nothing. The 3-shot baseline uses three fixed training pairs (ids 826, 432, 155: a lookup, a calculation and a refusal). Every model is scored on the unchanged 30 Phase 1 questions with greedy decoding, at most 96 new tokens and the Phase 2 scoring code (18 key-value and 4 decline questions automatic; 8 open questions graded 1/0.5/0 by two graders); the graders agreed on 87.8% of 41 distinct answers; 4 disagreements were settled by discussion, the rest use the mean of the two grades.

## 3. Training settings and cost

LoRA r=16, alpha=32, dropout 0.05 on all linear layers (q, k, v, o, gate, up, down); AdamW, learning rate 2e-4, linear schedule with 10% warmup (15 steps), batch 2 x 8 accumulation = 16, 3 epochs = **144 optimizer steps** (ceil(760/2) = 380 micro-batches = 48 steps per epoch), fp16 mixed precision, seed 42, validation loss every 25 steps and at step 144, best checkpoint by validation loss. LoRA loads the base in fp16, QLoRA in 4-bit NF4 with fp16 compute; the same script (`train_lora.py --load-4bit`) keeps every other setting identical (we do not call `prepare_model_for_kbit_training`, so neither run uses gradient checkpointing or fp32 casts). Smoke tests used 20 steps instead of 60, because 60 steps would already be 42% of the full run.

| Run | Trainable params | Est. memory | Peak memory | Time | Adapter | Best val. loss (step) |
|---|---:|---:|---:|---:|---:|---:|
| LoRA (16-bit) | 18,087,936 | 5.43 GiB | 4.96 GiB | 5.9 min | 69.0 MB | 0.2793 (144) |
| QLoRA (4-bit) | 18,087,936 | 3.28 GiB | 2.77 GiB | 6.9 min | 69.0 MB | 0.2955 (144) |
| QLoRA, Unsloth | 18,087,936 | 3.28 GiB | 2.08 GiB | 5.0 min | 69.0 MB | 0.2942 (144) |

Estimates (Step 06, before training): fp16 weights 3.19 GiB vs NF4 1.03 GiB; 18,087,936 trainable parameters at 16 bytes each (fp32 weight, gradient, two AdamW states) = 0.27 GiB; activations for batch 2 x 197 tokens about 2.0 GiB. Peak memory = `torch.cuda.max_memory_allocated()` after `reset_peak_memory_stats()`; time = wall clock of the full run incl. validation; GPU: Tesla T4.

**Hyperparameter ablation.** To check that our settings are reasonable, we trained four short QLoRA runs (1 epoch = 48 steps each, one setting changed per run, alpha = 2 x rank, everything else as above) and scored them on the 22 auto-scored questions:

| Run | Trainable params | Best val. loss | Auto acc. (22) | Refusal | Time | Peak mem. |
|---|---:|---:|---:|---:|---:|---:|
| reference (r=16, lr 2e-4) | 18,087,936 | 0.4819 | 18.2% | 75.0% | 2.38 min | 2.765 GiB |
| rank 8 | 9,043,968 | 0.6105 | 13.6% | 50.0% | 2.32 min | 2.612 GiB |
| rank 32 | 36,175,872 | 0.3993 | 18.2% | 75.0% | 2.31 min | 3.07 GiB |
| learning rate 1e-4 | 18,087,936 | 0.7179 | 4.5% | 0.0% | 2.19 min | 2.765 GiB |

Training time hardly changed (2.2-2.4 min each). rank 32 reached the lowest validation loss (0.3993 vs 0.4819) but the same test accuracy (18.2%) as rank 16, for 0.30 GiB more memory; rank 8 was worse on validation loss (0.6105) and declined one fewer should-decline question. The lower learning rate 1e-4 was clearly under-trained after 48 steps (validation loss 0.7179, 4.5% accuracy, 0.0% refusal accuracy). Every run got 1/18 key values: none of these settings fixes the missing numeric knowledge. Differences of one question (4.5 points of 22) are within noise, but the pattern supports r = 16 and lr = 2e-4 (the brief's starting point) for the main runs: rank 8 lost validation loss and a refusal, and rank 32 cost more memory without a gain on the test questions.

![Training and validation loss of the LoRA, QLoRA and Unsloth runs](<../../Notebooks/QLoRA/Results/LoRA vs QLoRA/loss_curves.png>){ width=100% }

## 4. Unsloth

With the same model, data, adapter, 144 steps and training loop, Unsloth took 5.0 min vs 6.9 min for standard QLoRA (-27.8%) and peaked at 2.08 GiB vs 2.77 GiB (-24.8%). Best validation loss 0.2942 vs 0.2955; accuracy 23.3% vs 23.3%, refusal accuracy 100.0% vs 100.0%. Unsloth was faster and used less memory in our setup. Differences we could not remove: Unsloth's own NF4 loading and fused kernels; we kept dropout 0.05 and no gradient checkpointing for comparability, which disables part of Unsloth's fast path (see `unsloth_vs_qlora.md`). Unsloth also installed its own library versions (transformers 5.18.0 vs 5.27.1), so part of the difference may come from the software stack.

## 5. Local deployment

The LoRA adapter (chosen by: higher accuracy: LoRA 28.3 vs QLoRA 23.3) was merged into the fp16 base with `merge_and_unload()`; on 5 test questions the merged model gave 5 identical answers to the unmerged adapter. 
llama.cpp (`convert_hf_to_gguf.py`, then `llama-quantize Q4_K_M`, commit db1abdd) produced a 3.19 GiB F16 file and a **1,056 MB Q4_K_M file** (31% of F16), verified by reading its metadata (llama architecture, ChatML template, EOS id 2). 
We use **Ollama** with a Modelfile that has SmolLM2's ChatML template, the training system prompt, stop tokens `<|im_end|>` and `<|im_start|>`, temperature 0, `num_predict 96` and `repeat_penalty 1.0` (Ollama's default 1.1 would differ from our greedy decoding); we checked that Ollama's prompt has exactly the same 107 tokens as `apply_chat_template` for a test question. 
On the laptop (Zenbook UX3404VC_UX3404VC 13th Gen Intel(R) Core(TM) i9-13900H, 16.8 GB RAM, GPU: NVIDIA GeForce RTX 3050 4GB Laptop GPU; Intel(R) Iris(R) Xe Graphics; Ollama 0.40.22) the model generated **66.4 tokens/s** (Ollama eval timings over the 30 questions), 2.61 s per answer, and stopped at `<|im_end|>` in 29/30 answers.

## 6. Results

| Phase | Model | Method | Accuracy | Refusal acc. | Peak GPU mem. | Training time | Key values |
|---|---|---|---|---|---|---|---|
| 2 | SmolLM2-135M base | No training | 0.0% | 0.0% (0 / 4) | — | — | 0 / 18 |
| 2 | 135M + CPT | Full fine-tuning | 1.7% | 0.0% (0 / 4) | not recorded | not recorded | 0 / 18 |
| 2 | 135M + CPT + SFT | Full fine-tuning | 20.8% | 100.0% (4 / 4) | not recorded | not recorded | 0 / 18 |
| 3 | 1.7B, zero-shot | No training | 10.8% | 25.0% (1 / 4) | — | — | 1 / 18 |
| 3 | 1.7B, 3-shot prompt | No training | 23.3% | 75.0% (3 / 4) | — | — | 2 / 18 |
| 3 | 1.7B + SFT | LoRA (16-bit base) | 28.3% | 100.0% (4 / 4) | 4.963 GiB | 5.91 min | 1 / 18 |
| 3 | 1.7B + SFT | QLoRA (4-bit base) | 23.3% | 100.0% (4 / 4) | 2.765 GiB | 6.94 min | 0 / 18 |
| 3 | 1.7B + SFT | QLoRA with Unsloth | 23.3% | 100.0% (4 / 4) | 2.079 GiB | 5.01 min | 0 / 18 |
| 3 | Best model (LoRA), Q4_K_M GGUF, laptop | Local deployment (Ollama) | 25.0% | 100.0% (4 / 4) | — | — | 1 / 18 |

Phase 2 rows are copied from the Phase 2 scoreboard (not re-scored). One question = 3.3 points.

![Accuracy of every Phase 3 model, split by question type](<../../Notebooks/Phase 3 Evaluation/Figures10/model_accuracy.png>){ width=85% }

## 7. Error analysis

For the best fine-tuned model (LoRA) every answer below full marks was labelled by explicit rules (`error_analysis.py`, evidence per question in `Notebooks/Phase 3 Evaluation/Results/Analysis/error_analysis.md`): 21 missing knowledge, 2 refusal error, 1 forgetting. 
LoRA and QLoRA gave different answer text on 23 questions and different scores on 6 (Q2, Q6, Q12, Q19, Q26, Q28). 
The laptop Q4_K_M model and the fp16 merged model differed in text on 26 questions and in score on 4 of the questions scored for both (Q2, Q6, Q10, Q28). 
Correct key values (of 18): zeroshot 1/18, threeshot 2/18, lora 1/18, qlora 0/18, unsloth 0/18, merged_fp16 1/18, gguf_q4 1/18, phase2_smollm2_sft 0/18. 
Over-refusals (declining an answerable question): zeroshot 0, threeshot 0, lora 2, qlora 3, unsloth 3, merged_fp16 2, gguf_q4 1.

## 8. Reflection

**1. Memory and time.** QLoRA saved 2.20 GiB of peak memory (44%) and its training time differed by +1.0 min (+17%; 4-bit weights are dequantized in every forward and backward pass). Our estimates were 5.43 GiB (LoRA) and 3.28 GiB (QLoRA) against measured 4.963 and 2.765 GiB (the estimates were +9% and +19% off); the weight terms are exact, so the gap is in our activation estimate, which assumed every batch is padded to the longest example and that every LoRA input is kept in fp32.

**2. Effect of 4-bit.** Training: LoRA 28.3% vs QLoRA 23.3%, with different scores on 6 question(s) (Q2, Q6, Q12, Q19, Q26, Q28), although the wording differed on 23; validation loss 0.2793 vs 0.2955, and QLoRA declined 3 answerable questions (Q4, Q5, Q8) vs 2 for LoRA (Q4, Q8). Deployment: fp16 merged 28.3% vs Q4_K_M 25.0%, different scores on 4 question(s) scored for both (Q2, Q6, Q10, Q28). Per-question answers are in `disagreements_*.csv`.

**3. Against Phase 2 and few-shot.** LoRA reached 28.3% vs 20.8% for the Phase 2 SmolLM2-135M SFT model and 23.3% for the 3-shot prompt (10.8% zero-shot); key values 1/18 vs 0/18 in Phase 2 and 2/18 for 3-shot. Fine-tuning mainly bought behaviour: refusal accuracy 100.0% vs 75.0% (3-shot) and 25.0% (zero-shot), and every answer ended at `<|im_end|>` (30/30). On the 22 auto-scored questions the fine-tuned model was right on 1 question(s) the 3-shot prompt missed and wrong on 1 it got (exact McNemar p = 1.0); against Phase 2: 1 vs 0 (p = 1.0). With 30 questions one question is 3.3 points and a 95% interval is about +/-11-15 points, so only differences of several questions with a small p-value are more than noise.

**4. What we would ship.** The Q4_K_M GGUF of the LoRA model: it runs offline on an ordinary laptop at 66.4 tokens/s from a 1,056 MB file, keeps the trained answer format and refusals (refusal accuracy 100.0%), and scored 25.0% (22.7% on the 22 auto-scored questions, the same as the fp16 merged model). Because it still gets only 1/18 key values right, we would ship it only with a clear warning, or with retrieval from our nutrition table so numbers come from the data rather than the weights.

## 9. Contributions

- **Ayah Batayneh**: wrote the memory estimate before training, ran the LoRA and QLoRA fine-tuning (train_lora.py), built the cost table, and uploaded both adapters with model cards.
- **Lama Emran**: prepared the Phase 3 data (messages format, validation split, few-shot examples), wrote score.py, scored the baselines and all fine-tuned models, and led the scoreboard and error analysis.
- **Majd Aleyadeh**: ran the Unsloth comparison with the QLoRA settings (train_unsloth.py), merged the adapter and converted it to the Q4_K_M GGUF file, and deployed and measured the model in Ollama on a laptop.

All three: hand-graded the answers in rotating pairs, answered the four reflection questions, wrote the report and recorded the video.
