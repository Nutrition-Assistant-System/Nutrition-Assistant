# Step 06: theoretical memory estimate (before training)

Model `HuggingFaceTB/SmolLM2-1.7B-Instruct` @ `31b70e2e86`: 1,711,376,384 parameters (24 layers, hidden 2048, MLP 8192, 32 heads, 32 KV heads, vocab 49152, tied embeddings).
LoRA r=16 on all linear layers (q,k,v,o,gate,up,down): **18,087,936 trainable parameters** (1.057% of the base); the PEFT count on the meta device gives 18,087,936.

| Component (GiB) | LoRA (fp16 base), seq 256 | LoRA (fp16 base), seq 197 | QLoRA (NF4 base), seq 256 | QLoRA (NF4 base), seq 197 |
|---|---:|---:|---:|---:|
| base_weights | 3.188 | 3.188 | 1.031 | 1.031 |
| lora_weights_fp32 | 0.067 | 0.067 | 0.067 | 0.067 |
| gradients_fp32 | 0.067 | 0.067 | 0.067 | 0.067 |
| adamw_states_fp32 | 0.135 | 0.135 | 0.135 | 0.135 |
| activations_transformer_layers | 1.266 | 0.891 | 1.266 | 0.891 |
| activations_lora_saved_inputs | 1.177 | 0.906 | 1.177 | 0.906 |
| activations_logits_and_loss | 0.234 | 0.18 | 0.234 | 0.18 |
| total | 6.13 | 5.43 | 3.98 | 3.28 |

Bytes per element: fp16 weight 2, NF4 weight 0.5 + 4/64 (absmax), LoRA weight/gradient fp32 4 each, AdamW 8.

- Theoretical estimate written before training; compare with measured torch.cuda.max_memory_allocated().
- Batches are padded to the longest example in the batch, so 197 tokens is the realistic worst case; 256 is the configured cap.
- max_memory_allocated() excludes the CUDA context (~0.3-0.5 GB) and allocator fragmentation; nvidia-smi shows more.
- QLoRA keeps the tied embedding/lm_head and RMSNorm weights in fp16 (bitsandbytes quantizes nn.Linear layers only).
- QLoRA also dequantizes one weight matrix at a time during forward/backward (a few tens of MB, not counted).
- Unsloth uses the same parameter, gradient and optimizer memory as QLoRA; its kernels change activation memory.
