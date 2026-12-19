"""QLoRA ablation (1 epoch each): validation loss and auto-scored accuracy per setting.

    python Notebooks/QLoRA/Code/make_figures.py

Reads results/analysis/ablation_table.csv (from ablation_table.py). Writes figures/qlora_ablation.png/.pdf.
"""
import os, sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Phase 3 Shared Code"))
from shared.config import rp                                         # noqa: E402
from shared import plot_style as S                                         # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS = {"ablation_r8": "rank 8", "ablation_ref": "rank 16 (reference)", "ablation_r32": "rank 32",
          "ablation_lr1e-4": "rank 16, lr 1e-4"}


def main():
    d = pd.read_csv(rp("analysis", "ablation_table.csv"))
    d = d[d.status == "done"].set_index("run").reindex([k for k in LABELS if k in set(d.run)]).iloc[::-1]
    names = [LABELS[k] for k in d.index]
    colors = [S.CRIMSON if k == "ablation_ref" else S.BLUE for k in d.index]
    S.style()
    fig, axes = S.plt.subplots(1, 2, figsize=(7.0, 2.2), sharey=True)
    for ax, col, title, fmt in ((axes[0], "best_val_loss", "Validation loss (lower is better)", "{:.3f}"),
                                (axes[1], "auto_accuracy_22", "Auto-scored accuracy, 22 questions (%)", "{:.1f}%")):
        ax.barh(names, d[col], color=colors, height=0.6)
        for y, v in enumerate(d[col]):
            ax.text(v + d[col].max() * 0.02, y, fmt.format(v), va="center", color=S.INK)
        ax.set_xlim(0, d[col].max() * 1.25)
        ax.grid(axis="y", visible=False)
        ax.set_title(title)
    fig.suptitle("QLoRA ablation, 1 epoch each (crimson = reference setting)", x=0.01, ha="left",
                 fontsize=9.5, fontweight="bold", color=S.INK, y=1.04)
    S.save(fig, os.path.join(os.path.dirname(HERE), "Figures08"), "qlora_ablation")


if __name__ == "__main__":
    main()
