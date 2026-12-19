"""One figure style for Phase 3, in the Phase 2 palette (Notebooks/Supervised Fine-Tuning/SmolLM2/Code/src/plots.py)."""
import json, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CRIMSON, BLUE, PINK = "#A4193E", "#5C8CE6", "#D35697"          # the Phase 2 model colours, in this order
INK, INK2, MUTED = "#19131B", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
METHOD_COLORS = {"lora": CRIMSON, "qlora": BLUE, "unsloth": PINK}  # same as the loss curves


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlecolor": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
        "axes.facecolor": SURFACE, "legend.frameon": False, "figure.dpi": 110})


def save(fig, folder, name):
    os.makedirs(folder, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(folder, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(folder, name + ".png"))


def load_json(path):
    return json.load(open(path)) if os.path.exists(path) else None
