| Method | Trainable params | Est. GPU memory | Measured peak GPU memory | Training time | Steps | Adapter size | Best val. loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| LoRA (16-bit base) | 18,087,936 | 5.43 GiB | 4.963 GiB | 5.9 min | 144 | 69.0 MB | 0.2793 |
| QLoRA (4-bit base) | 18,087,936 | 3.28 GiB | 2.765 GiB | 6.9 min | 144 | 69.0 MB | 0.2955 |
| QLoRA with Unsloth | 18,087,936 | 3.28 GiB | 2.079 GiB | 5.0 min | 144 | 69.0 MB | 0.2942 |

Estimates: step 06 (written before training; batch 2, longest example 197 tokens). Measured: torch.cuda.max_memory_allocated() after reset_peak_memory_stats(), wall-clock of trainer.train(), same 144 steps, Tesla T4.
