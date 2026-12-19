| Change | r / alpha | LR | Steps | Trainable params | Best val. loss | Auto acc. (22) | Key values | Refusal | Time | Peak mem. |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reference (r=16, lr 2e-4) | 16 / 32 | 0.0002 | 48 | 18,087,936 | 0.4819 | 18.2% | 1/18 | 75.0% | 2.38 min | 2.765 GiB |
| rank 8 | 8 / 16 | 0.0002 | 48 | 9,043,968 | 0.6105 | 13.6% | 1/18 | 50.0% | 2.32 min | 2.612 GiB |
| rank 32 | 32 / 64 | 0.0002 | 48 | 36,175,872 | 0.3993 | 18.2% | 1/18 | 75.0% | 2.31 min | 3.07 GiB |
| learning rate 1e-4 | 16 / 32 | 0.0001 | 48 | 18,087,936 | 0.7179 | 4.5% | 1/18 | 0.0% | 2.19 min | 2.765 GiB |

QLoRA (4-bit NF4 base), same data, seed, batch 16, warmup 10%, evaluation and scoring as the main runs; one setting changed per row; alpha = 2 x rank so the LoRA scale stays the same. Short schedule (1 epoch) for all rows, so compare rows with the reference row. Accuracy is the auto-scored part (22 questions); one question = 4.5 points of it, so differences of one or two questions are within noise.
