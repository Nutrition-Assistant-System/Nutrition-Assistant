"""Generation speed of the Q4_K_M GGUF model in Ollama on the laptop, per test question.

    python "Notebooks/Local Deployment/Code/make_figures.py"

Reads Results/Deployment/laptop_speed.csv and laptop_benchmark.json (from local_benchmark.py). Writes Figures11/laptop_speed.png/.pdf.
"""
import os, sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Phase 3 Shared Code"))
from shared.config import rp                                               # noqa: E402
from shared import plot_style as S                                         # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(os.path.dirname(HERE), "Figures11")


def laptop_speed():
    p = rp("deployment", "laptop_speed.csv")
    if not os.path.exists(p):
        print("no laptop benchmark yet; skipped laptop_speed")
        return
    d = pd.read_csv(p)
    b = S.load_json(rp("deployment", "laptop_benchmark.json")) or {}
    med = d.gen_tokens_per_s.median()
    S.style()
    fig, ax = S.plt.subplots(figsize=(7.0, 2.1))
    ax.scatter(d.id, d.gen_tokens_per_s, s=22, color=S.BLUE, zorder=3, edgecolors="white", linewidths=0.8)
    ax.axhline(med, color=S.CRIMSON, lw=1.5)
    ax.text(0.8, med + 2, f"median {med:.1f} tokens/s", va="bottom", color=S.INK, fontsize=8)
    ax.set_xlim(0, d.id.max() + 1)
    ax.set_ylim(0, d.gen_tokens_per_s.max() * 1.15)
    ax.set_xlabel("Test question")
    ax.set_ylabel("Tokens / s")
    spec = b.get("specs", {})
    gpu = spec.get("nvidia_gpu", "").split(",")[0].replace("NVIDIA GeForce ", "") or "CPU only"
    ax.set_title(f"Laptop generation speed per question: Q4_K_M GGUF in Ollama ({gpu})")
    S.save(fig, FIG, "laptop_speed")


if __name__ == "__main__":
    laptop_speed()
