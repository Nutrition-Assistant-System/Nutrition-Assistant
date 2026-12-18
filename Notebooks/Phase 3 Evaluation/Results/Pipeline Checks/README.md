# Pipeline checks (not scoreboard rows)

These runs were made on 2026-12-12 in a CPU-only container (4-core Intel Xeon @ 2.10 GHz, 15 GB RAM, no GPU)
to test the Phase 3 pipeline end to end with the **real, untuned** SmolLM2-1.7B-Instruct before any GPU time is
spent. They are genuine outputs, but they are **not** the step 05 baseline rows: those must be produced on the
Colab T4 in fp16, like the fine-tuned models, so that every scoreboard row shares the same hardware and precision.
Hand grades for the 8 manual questions were not collected for these runs.

| Run | Backend | Auto-scored (22) | Key values | Refusal | Stopped at `<\|im_end\|>` | Mean new tokens |
|---|---|---|---|---|---|---|
| `base_zeroshot_hf_cpu_fp32` | Transformers 5.27.1, fp32, CPU | 9.1% | 1 / 18 | 25% (1 / 4) | 25 / 30 | 43.1 |
| `base_zeroshot_ollama_q4_cpu` | llama.cpp Q4_K_M GGUF in Ollama 0.40.22, CPU | 9.1% | 1 / 18 | 25% (1 / 4) | 23 / 30 | 60.4 |

What these checks established:

1. **Chat template and system prompt in Ollama are identical to training.** For test question 1, Ollama's
   `prompt_eval_count` was 107 tokens, exactly the length of `tokenizer.apply_chat_template(messages,
   add_generation_prompt=True)`; with no system message in the request, Ollama inserted the Modelfile `SYSTEM`
   prompt and the count was again 107.
2. **The GGUF route works for this model.** llama.cpp (commit `8ea3a8c`) converted the base model to a
   3,424,735,904-byte F16 GGUF and a **1,055,609,504-byte (1.06 GB) Q4_K_M GGUF** (31% of F16; 144 Q4_K, 25 Q6_K and
   49 F32 tensors; llama architecture, ChatML template and EOS id 2 in the metadata). The fine-tuned GGUF has the
   same architecture, so a similar size is expected, but its real size is measured in step 11.
3. **`score.py` works with both backends** and writes the same result columns, so the fp16-vs-GGUF comparison of
   step 12 can be computed directly.
4. **Quantization plus precision changes the untuned model's wording a lot:** 28 of 30 answers differ in text
   between fp32 Transformers and Q4_K_M Ollama, although the auto-scores are the same on all 22 auto-scored
   questions. This is why step 12 compares the fine-tuned fp16 merged model with its Q4_K_M file question by question,
   instead of assuming they agree.
5. The untuned model often adds caveats and runs past 96 tokens (5-7 of 30 answers), and gets only 1 of 18 key
   values exactly right: the zero-shot row is a low bar, but not zero.

Note: in this container Ollama also produced two different answers for the same prompt sent twice (prompt-cache
reuse on CPU). The laptop benchmark therefore records every answer it scores rather than re-generating.
