"""Accuracy of every Phase 3 model, split by question type.

    python "Notebooks/Phase 3 Evaluation/Code/make_figures.py"

Reads results/eval/results_<model>.csv (final scores after hand grading). Writes figures/model_accuracy.png/.pdf.
"""
import os, sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Phase 3 Shared Code"))
from shared.config import rp                                         # noqa: E402
from shared import plot_style as S                                         # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = [("zeroshot", "Zero-shot (no training)"), ("threeshot", "3-shot prompt"), ("lora", "LoRA"),
          ("qlora", "QLoRA"), ("unsloth", "QLoRA with Unsloth"), ("merged_fp16", "LoRA merged (fp16)"),
          ("gguf_q4", "LoRA Q4_K_M GGUF (laptop)")]
TYPES = [("key_match", "Key value (auto, 18)", S.CRIMSON), ("decline", "Should decline (auto, 4)", S.BLUE),
         ("manual", "Hand-graded (8)", S.PINK)]


def main():
    rows = []
    for key, label in MODELS:
        p = rp("eval", f"results_{key}.csv")
        if not os.path.exists(p):
            continue
        r = pd.read_csv(p, dtype={"id": str})
        if r.final_score.isna().any():
            raise SystemExit(f"{key}: some answers are not graded yet; run collect_grades.py first")
        # share of the 30-question accuracy that each question type contributes (one question = 3.33 points)
        rows.append({"label": label, **{t: 100 * r.loc[r.scoring == t, "final_score"].sum() / len(r) for t, _, _ in TYPES}})
    d = pd.DataFrame(rows).iloc[::-1]
    S.style()
    fig, ax = S.plt.subplots(figsize=(7.0, 2.9))
    left = [0.0] * len(d)
    for t, name, color in TYPES:
        ax.barh(d.label, d[t], left=left, color=color, height=0.62, label=name, edgecolor="white", linewidth=1.5)
        left = [a + b for a, b in zip(left, d[t])]
    for y, total in enumerate(left):
        ax.text(total + 0.6, y, f"{total:.1f}%", va="center", color=S.INK, fontsize=8.5)
    ax.set_xlim(0, max(left) + 6)
    ax.set_xlabel("Accuracy on the 30 test questions (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Accuracy by model, split by question type", pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=7.5)
    S.save(fig, os.path.join(os.path.dirname(HERE), "Figures10"), "model_accuracy")


if __name__ == "__main__":
    main()
