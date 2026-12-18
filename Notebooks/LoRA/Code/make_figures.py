"""Estimated vs measured peak GPU memory for LoRA and QLoRA.

    python Notebooks/LoRA/Code/make_figures.py

Reads results/memory/memory_estimate.json (made before training) and results/training/{lora,qlora}/metrics.json.
Writes figures/memory_estimate_vs_measured.png/.pdf.
"""
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Phase 3 Shared Code"))
from shared.config import rp                                         # noqa: E402
from shared import plot_style as S                                         # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = [("lora", "LoRA (16-bit base)", "LoRA (fp16 base), seq 197"),
        ("qlora", "QLoRA (4-bit base)", "QLoRA (NF4 base), seq 197")]
PARTS = [("base_weights", "Base model weights"),
         (("lora_weights_fp32", "gradients_fp32", "adamw_states_fp32"), "Adapter, gradients, optimizer"),
         (("activations_transformer_layers", "activations_lora_saved_inputs", "activations_logits_and_loss"), "Activations")]


def main():
    est = S.load_json(rp("memory", "memory_estimate.json"))["estimate_gib"]
    S.style()
    fig, ax = S.plt.subplots(figsize=(7.0, 2.4))
    colors = [S.CRIMSON, S.BLUE, S.PINK]
    labels = []
    for i, (key, label, est_key) in enumerate(RUNS):
        e = est[est_key]
        m = S.load_json(rp("training", key, "metrics.json"))
        y_est, y_meas = 2 * i + 1, 2 * i
        left = 0.0
        for j, (k, name) in enumerate(PARTS):
            v = sum(e[x] for x in ((k,) if isinstance(k, str) else k))
            ax.barh(y_est, v, left=left, color=colors[j], height=0.6, edgecolor="white", linewidth=1.5,
                    label=name if i == 0 else None)
            left += v
        ax.text(left + 0.08, y_est, f"{e['total']:.2f} GiB", va="center", color=S.INK)
        if m:
            ax.barh(y_meas, m["peak_gpu_memory_allocated_gib"], color=S.INK2, height=0.6,
                    label="Measured peak (torch)" if i == 0 else None)
            ax.text(m["peak_gpu_memory_allocated_gib"] + 0.08, y_meas, f"{m['peak_gpu_memory_allocated_gib']:.2f} GiB",
                    va="center", color=S.INK)
        labels += [(y_meas, f"{label}, measured"), (y_est, f"{label}, estimate")]
    ax.set_yticks([y for y, _ in labels], [t for _, t in labels])
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 6.6)
    ax.set_xlabel("Peak GPU memory (GiB), Tesla T4")
    ax.set_title("Memory estimate (before training) vs measured peak", pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, fontsize=7.2, handlelength=1.2, columnspacing=1.0)
    S.save(fig, os.path.join(os.path.dirname(HERE), "Figures06"), "memory_estimate_vs_measured")


if __name__ == "__main__":
    main()
