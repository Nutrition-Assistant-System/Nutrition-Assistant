"""Adds the Phase 3 section to Results/SCOREBOARD.md: the three Phase 2 rows (copied exactly as reported, not
re-scored) and the Phase 3 rows (read from the saved results files). Missing Phase 3 results are shown as "pending".

    python "Notebooks/Phase 3 Evaluation/Code/build_scoreboard.py"

The Phase 2 part of Results/SCOREBOARD.md is kept unchanged: only the text after the Phase 3 marker is rewritten.
Also writes Results/Analysis/scoreboard.json in this folder.
"""
import json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Phase 3 Shared Code"))
from shared.config import load_config, rp, REPO       # noqa: E402

MARKER = "<!-- Phase 3 rows below are written by Notebooks/Phase 3 Evaluation/Code/build_scoreboard.py -->"

# Copied verbatim from Results/SCOREBOARD.md (Phase 2, SmolLM2-135M pipeline, our best Phase 2 model).
# Phase 2 did not record peak GPU memory or training time.
PHASE2 = [
    {"phase": 2, "model": "Small model (SmolLM2-135M), base", "method": "No training", "accuracy": "0.0%",
     "refusal": "0.0% (0 / 4)", "memory": "—", "time": "—", "key_values": "0 / 18"},
    {"phase": 2, "model": "Small model + continued pretraining", "method": "Full fine-tuning", "accuracy": "1.7%",
     "refusal": "0.0% (0 / 4)", "memory": "not recorded", "time": "not recorded", "key_values": "0 / 18"},
    {"phase": 2, "model": "Small model + continued pretraining + SFT", "method": "Full fine-tuning", "accuracy": "20.8%",
     "refusal": "100.0% (4 / 4)", "memory": "not recorded", "time": "not recorded", "key_values": "0 / 18"},
]
P3 = [("zeroshot", "SmolLM2-1.7B-Instruct, zero-shot", "No training", None),
      ("threeshot", "SmolLM2-1.7B-Instruct, 3-shot prompt", "No training", None),
      ("lora", "SmolLM2-1.7B-Instruct + SFT", "LoRA (16-bit base)", "lora"),
      ("qlora", "SmolLM2-1.7B-Instruct + SFT", "QLoRA (4-bit base)", "qlora"),
      ("unsloth", "SmolLM2-1.7B-Instruct + SFT", "QLoRA with Unsloth", "unsloth"),
      ("gguf_q4", "Best model, Q4_K_M GGUF on a laptop", "Local deployment (Ollama)", None)]


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    cfg = load_config()
    rows = list(PHASE2)
    for key, model, method, run in P3:
        e = load(rp("eval", f"metrics_{key}.json"))
        t = load(rp("training", run, "metrics.json")) if run else None
        if key == "unsloth" and e is None and os.path.exists(rp("training", "unsloth", "install_error.log")):
            e = {"_install_failed": True}
        if key == "gguf_q4":
            ch = load(rp("eval", "deployment_choice.json")) or {}
            if ch.get("selected"):
                model = f"Best model ({ {'lora': 'LoRA', 'qlora': 'QLoRA'}.get(ch['selected'], ch['selected']) }), Q4_K_M GGUF on a laptop"
        if e is None:
            acc, ref, kv, status = "pending", "pending", "pending", "not run yet"
        elif e.get("_install_failed"):
            acc, ref, kv, status = "n/a", "n/a", "n/a", "Unsloth install failed (error documented)"
        else:
            if e["accuracy"] is not None:
                acc = f"{e['accuracy']}%"
            else:
                acc = f"pending ({e['n_pending_manual']} hand grades); auto-scored {e['accuracy_provisional_auto_only']}% of 22"
            dc, dt = e.get("declines_correct"), e.get("declines_total")
            ref = f"{e['refusal_accuracy']}% ({dc} / {dt})"
            kv = f"{e['key_values_correct']} / {e['key_values_total']}"
            status = "complete" if e["accuracy"] is not None else "hand grading pending"
            if e.get("grader_agreement_pct") is not None:
                status += f"; graders agreed {e['grader_agreement_count']}"
        if run:
            mem = f"{t['peak_gpu_memory_allocated_gib']} GiB" if t and not t.get("smoke_test") else "pending"
            tim = f"{t['train_time_min']} min" if t and not t.get("smoke_test") else "pending"
        else:
            mem, tim = "—", "—"
        rows.append({"phase": 3, "model": model, "method": method, "accuracy": acc, "refusal": ref,
                     "memory": mem, "time": tim, "key_values": kv, "status": status})
    lines = [MARKER, "", "## Phase 3 (and the Phase 2 rows it is compared with)", "",
             "30 test questions (`Data/test_questions.csv`, unchanged), greedy decoding (temperature 0), at most 96 new tokens, "
             "the same scoring for every model: 18 key-value questions and 4 should-decline questions scored automatically, "
             "8 open questions hand-graded 1 / 0.5 / 0 by two graders. Accuracy = mean score over all 30 questions "
             "(one question = 3.3 percentage points). Refusal accuracy = share of the 4 should-decline questions declined.",
             "",
             "| Phase | Model | Method | Accuracy | Refusal accuracy | Peak GPU memory | Training time | Key values | Status |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['phase']} | {r['model']} | {r['method']} | {r['accuracy']} | {r['refusal']} | {r['memory']} | "
                     f"{r['time']} | {r['key_values']} | {r.get('status', 'as reported in Phase 2')} |")
    gpu = None
    for run in ("lora", "qlora", "unsloth"):
        t = load(rp("training", run, "metrics.json"))
        if t and (t.get("versions") or {}).get("gpu"):
            gpu = t["versions"]["gpu"]
    bench = load(rp("deployment", "laptop_benchmark.json"))
    lines += ["",
              "- Phase 2 rows: copied exactly from the Phase 2 tables above (SmolLM2-135M, our best Phase 2 pipeline; the GPT-2 small "
              "rows are above too). Phase 2 did not record peak GPU memory or training time.",
              f"- Phase 3 training: {gpu or 'GPU pending'}, peak memory = `torch.cuda.max_memory_allocated()`, time = wall clock of "
              "the full 144-step run. Per-model results: `Notebooks/<model folder>/Results/Evaluation/`.",
              "- Phase 3 model: `HuggingFaceTB/SmolLM2-1.7B-Instruct` (pinned revision), its own ChatML template and one system prompt."]
    if bench:
        s = bench["specs"]
        lines.append(f"- Laptop: {s.get('cpu')}, {s.get('ram_gb')} GB RAM, GPU: {s.get('gpu') or 'none'}; GGUF {bench['gguf_mb']} MB; "
                     f"{bench['speed']['tokens_per_s_overall']} tokens/s (Ollama generation timings).")
    text = "\n".join(lines) + "\n"
    path = os.path.join(REPO, "Results", "SCOREBOARD.md")
    old = open(path, encoding="utf-8").read()
    phase2 = old.split(MARKER)[0].rstrip() + "\n\n"
    open(path, "w", encoding="utf-8").write(phase2 + text)
    os.makedirs(rp("analysis"), exist_ok=True)
    json.dump(rows, open(rp("analysis", "scoreboard.json"), "w"), indent=2)

    # warn if final hand grades flip the (provisional) deployment choice
    ch = load(rp("eval", "deployment_choice.json")) or {}
    el, eq = load(rp("eval", "metrics_lora.json")), load(rp("eval", "metrics_qlora.json"))
    if ch.get("selected") and el and eq and el["accuracy"] is not None and eq["accuracy"] is not None and not ch.get("based_on_final_human_grades"):
        better = "lora" if el["accuracy"] > eq["accuracy"] else "qlora" if eq["accuracy"] > el["accuracy"] else ch["selected"]
        if better != ch["selected"]:
            print(f"WARNING: with final hand grades {better.upper()} scores higher than the deployed {ch['selected'].upper()}. "
                  "Re-run compare_runs.py and step 11 for the other adapter.")
        else:
            print("Final hand grades confirm the deployment choice.")
    print(text)


if __name__ == "__main__":
    main()
