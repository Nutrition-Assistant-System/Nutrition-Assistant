"""Step 10: training cost table (estimates vs measurements), loss curves, Unsloth vs QLoRA comparison and the
choice of the model to deploy.

    python "Notebooks/Phase 3 Evaluation/Code/compare_runs.py"

Reads Notebooks/<model folder>/Results/Training/<run>/metrics.json + log_history.json, results/memory/memory_estimate.json and
results/eval/metrics_<key>.json. Any run that has not been executed yet is shown as "pending", never estimated.
Writes Notebooks/Phase 3 Evaluation/Results/Analysis/: cost_table.csv/.md, unsloth_vs_qlora.json/.md, loss_curves.png/.pdf, and
the Results/Evaluation folders of each model folder/deployment_choice.json.
"""
import json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Phase 3 Shared Code"))
from shared.config import load_config, rp            # noqa: E402

# Phase 2 palette (Notebooks/Supervised Fine-Tuning/SmolLM2/Code/src/plots.py): crimson, blue, pink + its inks and grid
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#19131B", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
RUNS = [("lora", "LoRA (16-bit base)", "LoRA (fp16 base), seq 197", "#A4193E", "-"),
        ("qlora", "QLoRA (4-bit base)", "QLoRA (NF4 base), seq 197", "#5C8CE6", "--"),
        ("unsloth", "QLoRA with Unsloth", "QLoRA (NF4 base), seq 197", "#D35697", ":")]


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def fmt(v, suffix="", nd=2):
    if v is None:
        return "pending"
    return f"{v:,.{nd}f}{suffix}" if isinstance(v, float) else f"{v:,}{suffix}"


def pct(a, b):
    return None if a is None or b in (None, 0) else round(100 * (a - b) / b, 1)


def main():
    cfg = load_config()
    os.makedirs(rp("eval"), exist_ok=True)
    est = load(rp("memory", "memory_estimate.json"))
    rows = []
    for key, label, est_key, _, _ in RUNS:
        m = load(rp("training", key, "metrics.json")) or {}
        e = load(rp("eval", f"metrics_{key}.json")) or {}
        rows.append({"key": key, "method": label,
                     "trainable_params": m.get("trainable_params"),
                     "trainable_pct": m.get("trainable_pct"),
                     "estimated_gpu_memory_gib": est["estimate_gib"][est_key]["total"] if est else None,
                     "measured_peak_gpu_memory_gib": m.get("peak_gpu_memory_allocated_gib"),
                     "peak_reserved_gib": m.get("peak_gpu_memory_reserved_gib"),
                     "training_time_min": m.get("train_time_min"),
                     "steps": m.get("actual_steps"),
                     "adapter_size_mb": m.get("adapter_size_mb"),
                     "best_val_loss": round(m["best_val_loss"], 4) if m.get("best_val_loss") is not None else None,
                     "best_step": m.get("best_step"),
                     "gpu": (m.get("versions") or {}).get("gpu"),
                     "accuracy": e.get("accuracy"), "accuracy_auto_only": e.get("accuracy_provisional_auto_only"),
                     "refusal_accuracy": e.get("refusal_accuracy"), "key_values_correct": e.get("key_values_correct"),
                     "eval_status": e.get("status", "pending"),
                     "status": "measured" if m and not m.get("smoke_test") else
                     ("install failed" if key == "unsloth" and os.path.exists(rp("training", "unsloth", "install_error.log")) else "pending")})
        r = rows[-1]
        r["estimate_error_pct"] = pct(r["estimated_gpu_memory_gib"], r["measured_peak_gpu_memory_gib"])
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(rp("analysis", "cost_table.csv"), index=False)
    md = ["| Method | Trainable params | Est. GPU memory | Measured peak GPU memory | Training time | Steps | Adapter size | Best val. loss |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if r["status"] == "install failed":
            md.append(f"| {r['method']} | Unsloth install failed: see results/training/unsloth/install_error.log | | | | | | |")
            continue
        md.append(f"| {r['method']} | {fmt(r['trainable_params'])} | {fmt(r['estimated_gpu_memory_gib'], ' GiB')} | "
                  f"{fmt(r['measured_peak_gpu_memory_gib'], ' GiB', 3)} | {fmt(r['training_time_min'], ' min', 1)} | {fmt(r['steps'])} | "
                  f"{fmt(r['adapter_size_mb'], ' MB', 1)} | {fmt(r['best_val_loss'], '', 4)} |")
    gpu = next((r["gpu"] for r in rows if r["gpu"]), None)
    md += ["", f"Estimates: step 06 (written before training; batch 2, longest example 197 tokens). Measured: "
           f"torch.cuda.max_memory_allocated() after reset_peak_memory_stats(), wall-clock of trainer.train(), "
           f"same 144 steps, {gpu or 'GPU pending'}."]
    open(rp("analysis", "cost_table.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))

    # ---- Unsloth vs standard QLoRA -----------------------------------------------------------
    q, u = rows[1], rows[2]
    comp = {}
    for f in ["measured_peak_gpu_memory_gib", "training_time_min", "best_val_loss", "adapter_size_mb", "trainable_params",
              "accuracy", "accuracy_auto_only", "refusal_accuracy", "key_values_correct"]:
        a, b = u[f], q[f]
        comp[f] = {"qlora": b, "unsloth": a, "abs_diff_unsloth_minus_qlora": None if a is None or b is None else round(a - b, 4),
                   "pct_diff": pct(a, b)}
    err = rp("training", "unsloth", "install_error.log")
    comp["unsloth_install_error"] = open(err).read()[-3000:] if os.path.exists(err) else None
    um = load(rp("training", "unsloth", "metrics.json")) or {}
    comp["differences"] = um.get("differences")
    json.dump(comp, open(rp("analysis", "unsloth_vs_qlora.json"), "w"), indent=2)
    lines = ["| Measure | QLoRA | Unsloth | Unsloth - QLoRA | % |", "|---|---:|---:|---:|---:|"]
    for f, v in comp.items():
        if isinstance(v, dict) and "qlora" in v:
            lines.append(f"| {f} | {fmt(v['qlora'])} | {fmt(v['unsloth'])} | {fmt(v['abs_diff_unsloth_minus_qlora'])} | {fmt(v['pct_diff'], '%', 1)} |")
    open(rp("analysis", "unsloth_vs_qlora.md"), "w").write("\n".join(lines) + "\n")

    # ---- loss curves -------------------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
                         "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "axes.facecolor": SURFACE,
                         "figure.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharex=True)
    any_run = False
    for key, label, _, color, ls in RUNS:
        h = load(rp("training", key, "log_history.json"))
        if not h:
            continue
        any_run = True
        tr = [(x["step"], x["loss"]) for x in h if "loss" in x and "eval_loss" not in x]
        ev = [(x["step"], x["eval_loss"]) for x in h if "eval_loss" in x]
        for ax, pts in ((axes[0], tr), (axes[1], ev)):
            if pts:
                xs, ys = zip(*pts)
                ax.plot(xs, ys, color=color, lw=2, ls=ls, marker="o" if ax is axes[1] else None, ms=4, label=label)
        b = load(rp("training", key, "metrics.json"))
        if b and b.get("best_step"):
            axes[1].scatter([b["best_step"]], [b["best_val_loss"]], s=60, facecolors="none", edgecolors=INK, zorder=5)
    for ax, t in ((axes[0], "Training loss"), (axes[1], "Validation loss, every 25 steps (ring = best)")):
        ax.set_title(t, fontsize=8, loc="left", color=INK, fontweight="bold")
        ax.set_xlabel("Optimizer step")
        ax.grid(axis="y", color=GRID, lw=0.6)
    if any_run:
        axes[1].legend(frameon=False, fontsize=7, loc="upper right")
    else:
        for ax in axes:
            ax.text(0.5, 0.5, "pending: no training run yet", ha="center", va="center", transform=ax.transAxes, color=MUTED)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(rp("analysis", f"loss_curves.{ext}"), dpi=200)

    # ---- deployment choice (brief Part C: the better of the two Part A models) ----------------
    el = load(rp("eval", "metrics_lora.json"))
    eq = load(rp("eval", "metrics_qlora.json"))
    choice = {"status": "pending: LoRA and QLoRA must both be scored first"}
    if el and eq:
        final = el["accuracy"] is not None and eq["accuracy"] is not None
        acc = (lambda m: m["accuracy"]) if final else (lambda m: m["accuracy_provisional_auto_only"])
        crit = [("accuracy" if final else "auto-scored accuracy (22 questions; hand grades pending)", acc(el), acc(eq)),
                ("refusal accuracy", el["refusal_accuracy"], eq["refusal_accuracy"]),
                ("key values correct", el["key_values_correct"], eq["key_values_correct"])]
        pick, reason = None, None
        for name, a, b in crit:
            if a is not None and b is not None and a != b:
                pick = "lora" if a > b else "qlora"
                reason = f"higher {name}: LoRA {a} vs QLoRA {b}"
                break
        if pick is None:
            pick = "lora"
            reason = ("tie on accuracy, refusal accuracy and key values; LoRA chosen because it was trained on the fp16 base, "
                      "the same precision it is merged into (a QLoRA adapter learned on NF4 weights is merged into fp16 weights it never saw)")
        drive = cfg["training"]["output_root"]
        choice = {"selected": pick, "adapter": f"{drive}/{pick}/best_adapter", "hub_repo": cfg["hub"][f"{pick}_repo"],
                  "reason": reason, "based_on_final_human_grades": final,
                  "status": "final" if final else "provisional: re-check after hand grading (Step 12 warns if the choice flips)",
                  "lora": {c[0]: c[1] for c in crit}, "qlora": {c[0]: c[2] for c in crit}}
    json.dump(choice, open(rp("eval", "deployment_choice.json"), "w"), indent=2)
    print("deployment choice:", json.dumps(choice, indent=2))


if __name__ == "__main__":
    main()
