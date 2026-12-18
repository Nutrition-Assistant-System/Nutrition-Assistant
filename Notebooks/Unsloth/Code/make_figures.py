"""Training cost of LoRA, QLoRA and Unsloth on the T4.

    python "Notebooks/Unsloth/Code/make_figures.py"

Reads the training metrics of LoRA, QLoRA and Unsloth. Writes Figures09/training_cost.png/.pdf.
"""
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Phase 3 Shared Code"))
from shared.config import rp                                         # noqa: E402
from shared import plot_style as S                                         # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(os.path.dirname(HERE), "Figures09")
RUNS = [("lora", "LoRA (16-bit)"), ("qlora", "QLoRA (4-bit)"), ("unsloth", "QLoRA + Unsloth")]


def training_cost():
    m = {k: S.load_json(rp("training", k, "metrics.json")) for k, _ in RUNS}
    runs = [(k, n) for k, n in RUNS if m[k]][::-1]
    S.style()
    fig, axes = S.plt.subplots(1, 3, figsize=(7.0, 1.9), sharey=True)
    for ax, col, title, fmt in ((axes[0], "peak_gpu_memory_allocated_gib", "Peak memory (GiB)", "{:.2f}"),
                                (axes[1], "train_time_min", "Time, 144 steps (min)", "{:.2f}"),
                                (axes[2], "best_val_loss", "Best val. loss", "{:.3f}")):
        vals = [m[k][col] for k, _ in runs]
        ax.barh([n for _, n in runs], vals, color=[S.METHOD_COLORS[k] for k, _ in runs], height=0.6)
        for y, v in enumerate(vals):
            ax.text(v + max(vals) * 0.03, y, fmt.format(v), va="center", color=S.INK)
        ax.set_xlim(0, max(vals) * 1.35)
        ax.grid(axis="y", visible=False)
        ax.set_title(title, fontsize=8.5)
    fig.suptitle("Training cost on a Tesla T4 (same data, settings and steps)", x=0.01, ha="left",
                 fontsize=9.5, fontweight="bold", color=S.INK, y=1.06)
    S.save(fig, FIG, "training_cost")


if __name__ == "__main__":
    training_cost()
