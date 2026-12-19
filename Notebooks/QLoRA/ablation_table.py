"""Step 08b: table of the small QLoRA hyperparameter ablation (rank and learning rate).

    python Notebooks/QLoRA/Code/ablation_table.py

Reads the Results folders of the Phase 3 model folders/training/ablation_*/metrics.json and the Results/Evaluation folders of each model folder/metrics_ablation_*.json and writes
Notebooks/Phase 3 Evaluation/Results/Analysis/ablation_table.csv and ablation_table.md. Runs that have not finished are listed as pending.
All ablation runs use the same short schedule (1 epoch = 48 steps by default), so they are compared with each
other (the "reference" run has the main settings), not with the 3-epoch main runs. Accuracy here is the
auto-scored part (18 key-value + 4 decline questions); the 8 hand-graded questions are not graded for ablations.
"""
import json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Phase 3 Shared Code"))
from shared.config import rp     # noqa: E402

RUNS = [("ablation_ref", "reference (r=16, lr 2e-4)"), ("ablation_r8", "rank 8"), ("ablation_r32", "rank 32"),
        ("ablation_lr1e-4", "learning rate 1e-4")]


def load(*p):
    path = rp(*p)
    return json.load(open(path)) if os.path.exists(path) else None


def main():
    rows = []
    for key, label in RUNS:
        t, e = load("training", key, "metrics.json"), load("eval", f"metrics_{key}.json")
        rows.append({"run": key, "change": label,
                     "lora_r": t and t.get("lora_r"), "lora_alpha": t and t.get("lora_alpha"),
                     "learning_rate": t and t.get("learning_rate"), "steps": t and t.get("actual_steps"),
                     "trainable_params": t and t.get("trainable_params"),
                     "best_val_loss": t and round(t["best_val_loss"], 4),
                     "auto_accuracy_22": e and e.get("accuracy_provisional_auto_only"),
                     "key_values_18": e and e.get("key_values_correct"),
                     "refusal_accuracy": e and e.get("refusal_accuracy"),
                     "train_time_min": t and t.get("train_time_min"),
                     "peak_gpu_memory_gib": t and t.get("peak_gpu_memory_allocated_gib"),
                     "status": "done" if t and e else ("trained, not scored" if t else "pending")})
    import pandas as pd
    pd.DataFrame(rows).to_csv(rp("analysis", "ablation_table.csv"), index=False)
    f = lambda v, s="": "pending" if v is None else f"{v:,}{s}" if isinstance(v, int) else f"{v}{s}"
    md = ["| Change | r / alpha | LR | Steps | Trainable params | Best val. loss | Auto acc. (22) | Key values | Refusal | Time | Peak mem. |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append(f"| {r['change']} | {f(r['lora_r'])} / {f(r['lora_alpha'])} | {f(r['learning_rate'])} | {f(r['steps'])} | "
                  f"{f(r['trainable_params'])} | {f(r['best_val_loss'])} | {f(r['auto_accuracy_22'], '%')} | {f(r['key_values_18'])}/18 | "
                  f"{f(r['refusal_accuracy'], '%')} | {f(r['train_time_min'], ' min')} | {f(r['peak_gpu_memory_gib'], ' GiB')} |")
    md += ["", "QLoRA (4-bit NF4 base), same data, seed, batch 16, warmup 10%, evaluation and scoring as the main runs; one "
           "setting changed per row; alpha = 2 x rank so the LoRA scale stays the same. Short schedule (1 epoch) for all rows, "
           "so compare rows with the reference row. Accuracy is the auto-scored part (22 questions); one question = 4.5 points "
           "of it, so differences of one or two questions are within noise."]
    open(rp("analysis", "ablation_table.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
