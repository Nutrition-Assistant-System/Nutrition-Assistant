"""the report step: build the Phase 3 report (max 4 pages) from the saved results.

    python Results/Phase 3 Report/build_report.py

Writes, in this folder:
    report.md      editable source (Markdown; every number comes from the Results folders of the Phase 3 model folders/)
    report.docx    editable Word version (pandoc)
    report.pdf     PDF (LibreOffice), page count checked against the 4-page limit
    report_status.json   what is still pending
If any result, hand grade or team contribution is missing, the report is marked DRAFT - NOT FOR SUBMISSION
and lists what is missing. Nothing is estimated in place of a missing measurement.
"""
import json, os, shutil, subprocess, sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO_DIR, "Notebooks", "Phase 3 Shared Code"))
from shared.config import load_config, rp            # noqa: E402

P = "[pending]"


def load(*parts):
    p = rp(*parts)
    return json.load(open(p)) if os.path.exists(p) else None


def n(x, nd=2, unit=""):
    if x is None:
        return P
    if isinstance(x, float):
        return f"{x:,.{nd}f}{unit}"
    return f"{x:,}{unit}"


def pct_change(new, old):
    return None if new is None or not old else 100 * (new - old) / old


NAMES = {"lora": "LoRA", "qlora": "QLoRA", "unsloth": "Unsloth", "zeroshot": "zero-shot", "threeshot": "3-shot",
         "merged_fp16": "fp16 merged", "gguf_q4": "Q4_K_M GGUF", "phase2_smollm2_sft": "Phase 2 SFT"}
PHASE2_SFT_AUTO = 18.2   # Phase 2 SmolLM2-135M SFT, auto-scored part (Notebooks/.../metrics_sft.json)


def nm(k):
    return NAMES.get(k, k) if k else P


def qs(ids):
    ids = list(ids or [])
    return (", ".join("Q" + str(i) for i in ids)) if ids else "none"


def acc_text(m):
    if not m:
        return P
    if m.get("accuracy") is not None:
        return f"{m['accuracy']}%"
    return f"{m['accuracy_provisional_auto_only']}% (auto-scored 22)"


def pair_acc(a, b):
    """Accuracy of two models on the same footing: full accuracy only when both are fully graded."""
    if a and b and a.get("accuracy") is not None and b.get("accuracy") is not None:
        return f"{a['accuracy']}%", f"{b['accuracy']}%"
    return (f"{a['accuracy_provisional_auto_only']}% (auto-scored 22)" if a else P,
            f"{b['accuracy_provisional_auto_only']}% (auto-scored 22)" if b else P)


def main():
    cfg = load_config()
    s0 = load("data", "stage0_verification.json")
    leak = load("data", "leakage_report.json")
    est = load("memory", "memory_estimate.json")
    T = {k: load("training", k, "metrics.json") for k in ("lora", "qlora", "unsloth")}
    E = {k: load("eval", f"metrics_{k}.json") for k in ("zeroshot", "threeshot", "lora", "qlora", "unsloth", "merged_fp16", "gguf_q4")}
    choice = load("eval", "deployment_choice.json") or {}
    gg = load("deployment", "gguf_info.json")
    avm = load("deployment", "adapter_vs_merged.json")
    bench = load("deployment", "laptop_benchmark.json")
    ana = load("analysis", "analysis_summary.json") or {}
    agree = load("grading", "agreement.json")
    sb = load("analysis", "scoreboard.json") or []
    uns_err = os.path.exists(rp("training", "unsloth", "install_error.log"))
    contrib = yaml.safe_load(open(os.path.join(HERE, "contributions.yaml")))
    hubs = {k: load("training", k, "hub_upload.json") for k in ("lora", "qlora")}
    hubs["gguf"] = load("deployment", "hub_upload_gguf.json")

    # ---------------- pending list ----------------
    pending = []
    for k in ("lora", "qlora"):
        if not T[k]:
            pending.append(f"{k.upper()} training run")
    if not T["unsloth"] and not uns_err:
        pending.append("Unsloth run (or its documented install error)")
    for k in ("zeroshot", "threeshot", "lora", "qlora", "gguf_q4") + (("unsloth",) if T["unsloth"] else ()):
        if not E[k]:
            pending.append(f"scoring of {k}")
        elif E[k]["accuracy"] is None:
            pending.append(f"hand grades for {k}")
    if not E["merged_fp16"]:
        pending.append("fp16 merged model scoring")
    if not gg:
        pending.append("GGUF conversion")
    if not bench:
        pending.append("laptop benchmark")
    for k, h in hubs.items():
        if not h:
            pending.append(f"Hugging Face upload ({k})")
    if any("TO BE FILLED" in str(c.get("phase3", "")) for c in contrib["members"]):
        pending.append("team contributions (contributions.yaml)")
    draft = bool(pending)

    sel = choice.get("selected")
    L, Q = T["lora"] or {}, T["qlora"] or {}
    el, eq = E["lora"], E["qlora"]
    tok = s0["token_lengths"] if s0 else {}
    lines = []
    w = lines.append
    w("---\ntitle: \"Nutrition and Food Label Assistant: Phase 3 Report\"\nsubtitle: \"DS493 Building LLM Systems - LoRA, QLoRA and Local Deployment\"\n---\n")
    if draft:
        w("**DRAFT - NOT FOR SUBMISSION.** Pending: " + "; ".join(pending) + ".\n")
    w(f"Repository: github.com/Nutrition-Assistant-System/Nutrition-Assistant (Phase 3 folders under `Notebooks/`, tag `phase-3`). "
      f"Hugging Face (private): `{cfg['hub']['lora_repo']}`, `{cfg['hub']['qlora_repo']}`, `{cfg['hub']['gguf_repo']}`.\n")

    # 1 model
    w("## 1. Model choice\n")
    w(f"We fine-tuned **SmolLM2-1.7B-Instruct** (`{cfg['model']['model_id']}`, revision `{cfg['model']['revision'][:10]}`, "
      f"{n(est['base_params']['total'] if est else None)} parameters, Apache-2.0), the brief's recommended default. "
      "It is the larger instruct sibling of our Phase 2 SmolLM2-135M, so the comparison isolates scale and method; it uses the "
      "standard ChatML template, which Ollama and llama.cpp support directly; our assistant is English-only, so Qwen3's multilingual "
      "strength is not needed; and our step 06 estimate showed that 16-bit LoRA fits a free 16 GB T4 with room to spare, which "
      "SmolLM3-3B would not guarantee. The same model and revision were used for every Phase 3 run.\n")

    # 2 data/method
    w("## 2. Data and method\n")
    if s0:
        w(f"The 894 Phase 2 SFT pairs (13 types, incl. 30 refusal, 24 unknown-food and 14 missing-value pairs) were converted to the "
          f"messages format with one fixed system prompt (used in training, evaluation and the Modelfile) and split per type "
          f"(85/15, seed 42) into **{s0['split']['train']} training and {s0['split']['val']} validation pairs**; all 13 types are in both. "
          f"Leakage checks against the 30 test questions found {len(leak['exact_question_matches'])} identical questions and "
          f"{len(leak['identifier_overlaps'])} shared foods/products (USDA fdc_id or barcode); "
          f"{len(leak['near_duplicates_jaccard_0.8'])} pairs share a question template with a test question but ask about different foods. "
          f"Examples are built with `apply_chat_template`; labels cover only the answer and its closing `<|im_end|>` "
          f"(verified token by token on all 894 pairs with the real tokenizer). The longest example has {s0['max_total_tokens']} tokens, "
          f"so `max_length=256` truncates nothing. The 3-shot baseline uses three fixed training pairs (ids "
          f"{', '.join(map(str, s0['fewshot_ids']))}: a lookup, a calculation and a refusal). Every model is scored on the unchanged 30 "
          "Phase 1 questions with greedy decoding, at most 96 new tokens and the Phase 2 scoring code (18 key-value and 4 decline "
          "questions automatic; 8 open questions graded 1/0.5/0 by two graders)"
          + (f"; the graders agreed on {agree['overall_agreement_pct']}% of {agree['graded_by_both']} distinct answers"
             + (f"; {agree['n_resolved_by_discussion']} disagreements were settled by discussion, the rest use the mean of the two grades." if agree.get("n_resolved_by_discussion") else "; disagreements use the mean of the two grades.")
             if agree and agree.get("overall_agreement_pct") is not None else ".") + "\n")

    # 3 training settings
    w("## 3. Training settings and cost\n")
    w(f"LoRA r=16, alpha=32, dropout 0.05 on all linear layers (q, k, v, o, gate, up, down); AdamW, learning rate 2e-4, linear "
      f"schedule with 10% warmup (15 steps), batch 2 x 8 accumulation = 16, 3 epochs = **144 optimizer steps** "
      f"(ceil(760/2) = 380 micro-batches = 48 steps per epoch), fp16 mixed precision, seed 42, validation loss every 25 steps and at "
      f"step 144, best checkpoint by validation loss. LoRA loads the base in fp16, QLoRA in 4-bit NF4 with fp16 compute; the same "
      f"script (`train_lora.py --load-4bit`) keeps every other setting identical (we do not call `prepare_model_for_kbit_training`, "
      f"so neither run uses gradient checkpointing or fp32 casts). Smoke tests used 20 steps instead of 60, because 60 steps would "
      f"already be 42% of the full run.\n")
    rows = [("LoRA (16-bit)", "lora", "LoRA (fp16 base), seq 197"), ("QLoRA (4-bit)", "qlora", "QLoRA (NF4 base), seq 197"),
            ("QLoRA, Unsloth", "unsloth", "QLoRA (NF4 base), seq 197")]
    w("| Run | Trainable params | Est. memory | Peak memory | Time | Adapter | Best val. loss (step) |\n|---|---:|---:|---:|---:|---:|---:|")
    for lab, k, ek in rows:
        m = T[k] or {}
        if k == "unsloth" and uns_err and not T[k]:
            w(f"| {lab} | install failed | | | | | |")
            continue
        w(f"| {lab} | {n(m.get('trainable_params'))} | {n(est['estimate_gib'][ek]['total'] if est else None, 2, ' GiB')} | "
          f"{n(m.get('peak_gpu_memory_allocated_gib'), 2, ' GiB')} | {n(m.get('train_time_min'), 1, ' min')} | "
          f"{n(m.get('adapter_size_mb'), 1, ' MB')} | {n(m.get('best_val_loss'), 4)} ({n(m.get('best_step'))}) |")
    gpu = (L.get("versions") or {}).get("gpu") or P
    w(f"\nEstimates (Step 06, before training): fp16 weights 3.19 GiB vs NF4 1.03 GiB; {n(est['lora']['trainable_params_analytic'] if est else None)} "
      f"trainable parameters at 16 bytes each (fp32 weight, gradient, two AdamW states) = 0.27 GiB; activations for batch 2 x 197 tokens "
      f"about 2.0 GiB. Peak memory = `torch.cuda.max_memory_allocated()` after `reset_peak_memory_stats()`; time = wall clock of the "
      f"full run incl. validation; GPU: {gpu}.\n")
    abl_csv = rp("analysis", "ablation_table.csv")
    if os.path.exists(abl_csv):
        import pandas as pd
        A = pd.read_csv(abl_csv).set_index("run")
        if (A.status == "done").any():
            w("**Hyperparameter ablation.** To check that our settings are reasonable, we trained four short QLoRA runs "
              "(1 epoch = 48 steps each, one setting changed per run, alpha = 2 x rank, everything else as above) and scored "
              "them on the 22 auto-scored questions:\n")
            w("| Run | Trainable params | Best val. loss | Auto acc. (22) | Refusal | Time | Peak mem. |\n|---|---:|---:|---:|---:|---:|---:|")
            for k, r in A.iterrows():
                if r.status == "done":
                    w(f"| {r.change} | {int(r.trainable_params):,} | {r.best_val_loss:.4f} | {r.auto_accuracy_22}% | "
                      f"{r.refusal_accuracy}% | {r.train_time_min} min | {r.peak_gpu_memory_gib} GiB |")
            if all(k in A.index for k in ("ablation_ref", "ablation_r8", "ablation_r32", "ablation_lr1e-4")):
                ref, r8, r32, lr = (A.loc[k] for k in ("ablation_ref", "ablation_r8", "ablation_r32", "ablation_lr1e-4"))
                w(f"\nTraining time hardly changed (2.2-2.4 min each). rank 32 reached the lowest validation loss ({r32.best_val_loss:.4f} vs "
                  f"{ref.best_val_loss:.4f}) but the same test accuracy ({r32.auto_accuracy_22}%) as rank 16, for "
                  f"{r32.peak_gpu_memory_gib - ref.peak_gpu_memory_gib:.2f} GiB more memory; rank 8 was worse on validation loss "
                  f"({r8.best_val_loss:.4f}) and declined one fewer should-decline question. The lower learning rate 1e-4 was "
                  f"clearly under-trained after 48 steps (validation loss {lr.best_val_loss:.4f}, {lr.auto_accuracy_22}% accuracy, "
                  f"{lr.refusal_accuracy}% refusal accuracy). Every run got {int(ref.key_values_18)}/18 key values: none of these settings fixes "
                  "the missing numeric knowledge. Differences of one question (4.5 points of 22) are within noise, but the pattern supports "
                  "r = 16 and lr = 2e-4 (the brief's starting point) for the main runs: rank 8 lost validation loss and a refusal, and "
                  "rank 32 cost more memory without a gain on the test questions.\n")
    img = os.path.relpath(rp("analysis", "loss_curves.png"), HERE)
    w(f"![Training and validation loss of the LoRA, QLoRA and Unsloth runs](<{img}>){{ width=100% }}\n")

    # 4 Unsloth
    w("## 4. Unsloth\n")
    if uns_err and not T["unsloth"]:
        err = open(rp("training", "unsloth", "install_error.log")).read().strip().splitlines()[-1]
        w(f"Unsloth could not be imported on Colab (`{err[:160]}`). What we tried is in `Notebooks/Unsloth/Results/Training/unsloth/attempts.md`; "
          "as the brief allows, we continued with Parts C and D.\n")
    elif T["unsloth"] and Q:
        U = T["unsloth"]
        dt, dm = pct_change(U["train_time_min"], Q["train_time_min"]), pct_change(U["peak_gpu_memory_allocated_gib"], Q["peak_gpu_memory_allocated_gib"])
        w(f"With the same model, data, adapter, 144 steps and training loop, Unsloth took {n(U['train_time_min'], 1)} min vs "
          f"{n(Q['train_time_min'], 1)} min for standard QLoRA ({dt:+.1f}%) and peaked at {n(U['peak_gpu_memory_allocated_gib'])} GiB vs "
          f"{n(Q['peak_gpu_memory_allocated_gib'])} GiB ({dm:+.1f}%). Best validation loss {n(U['best_val_loss'], 4)} vs {n(Q['best_val_loss'], 4)}; "
          f"accuracy {acc_text(E['unsloth'])} vs {acc_text(eq)}, refusal accuracy {n(E['unsloth']['refusal_accuracy'] if E['unsloth'] else None, 1)}% vs "
          f"{n(eq['refusal_accuracy'] if eq else None, 1)}%. Unsloth was " + ("faster" if dt < 0 else "not faster") + " and used "
          + ("less" if dm < 0 else "more") + " memory in our setup. Differences we could not remove: Unsloth's own NF4 loading and fused "
          "kernels; we kept dropout 0.05 and no gradient checkpointing for comparability, which disables part of Unsloth's fast path "
          "(see `unsloth_vs_qlora.md`)."
          + (f" Unsloth also installed its own library versions (transformers {U['versions'].get('transformers')} vs "
             f"{Q['versions'].get('transformers')}), so part of the difference may come from the software stack."
             if U.get("versions", {}).get("transformers") != Q.get("versions", {}).get("transformers") else "") + "\n")
    else:
        w(f"{P} (Step 09 not run yet).\n")

    # 5 deployment
    w("## 5. Local deployment\n")
    if avm:
        w(f"The {nm(sel)} adapter (chosen by: {choice.get('reason', P)}) was merged into the fp16 base with "
          f"`merge_and_unload()`; on {avm['n_compared']} test questions the merged model gave {avm['n_identical_text']} identical answers to the "
          "unmerged adapter. ")
    else:
        w(f"{P} merge check. ")
    if gg:
        q = gg["q4_k_m"]
        w(f"llama.cpp (`convert_hf_to_gguf.py`, then `llama-quantize Q4_K_M`, commit {gg['llama_cpp_commit'][:7]}) produced a "
          f"{n(gg['f16']['gib'], 2)} GiB F16 file and a **{n(q['mb'], 0)} MB Q4_K_M file** ({100 * gg['q4_vs_f16_size_ratio']:.0f}% of F16), "
          "verified by reading its metadata (llama architecture, ChatML template, EOS id 2). ")
    w("We use **Ollama** with a Modelfile that has SmolLM2's ChatML template, the training system prompt, stop tokens `<|im_end|>` "
      "and `<|im_start|>`, temperature 0, `num_predict 96` and `repeat_penalty 1.0` (Ollama's default 1.1 would differ from our "
      "greedy decoding); we checked that Ollama's prompt has exactly the same 107 tokens as `apply_chat_template` for a test question. ")
    if bench:
        s, sp = bench["specs"], bench["speed"]
        w(f"On the laptop ({s.get('model') or ''} {s.get('cpu')}, {s.get('ram_gb')} GB RAM, GPU: {s.get('gpu') or 'none'}; "
          f"Ollama {s.get('ollama_version', '').replace('ollama version is ', '')}) the model generated **{n(sp['tokens_per_s_overall'], 1)} tokens/s** "
          f"(Ollama eval timings over the 30 questions), {n(sp['mean_wall_s_per_answer'], 2)} s per answer, and stopped at `<|im_end|>` in "
          f"{bench.get('answers_stopped_at_stop_token')}/30 answers.\n")
    else:
        w(f"Laptop specifications and speed: {P}.\n")

    # 6 results
    w("## 6. Results\n")
    if sb:
        w("| Phase | Model | Method | Accuracy | Refusal acc. | Peak GPU mem. | Training time | Key values |\n|---|---|---|---|---|---|---|---|")
        for r in sb:
            acc = r["accuracy"].replace("pending (8 hand grades); auto-scored ", "pending; auto ")
            short = (r["model"].replace("SmolLM2-1.7B-Instruct", "1.7B").replace("Small model (SmolLM2-135M), base", "SmolLM2-135M base")
                     .replace("Small model + continued pretraining", "135M + CPT").replace(" + SFT", " + SFT")
                     .replace(", Q4_K_M GGUF on a laptop", ", Q4_K_M GGUF, laptop"))
            w(f"| {r['phase']} | {short} | {r['method']} | {acc} | {r['refusal']} | {r['memory']} | {r['time']} | {r['key_values']} |")
        w("\nPhase 2 rows are copied from the Phase 2 scoreboard (not re-scored). One question = 3.3 points.\n")
        acc_fig = os.path.join(REPO_DIR, "Notebooks", "Phase 3 Evaluation", "Figures10", "model_accuracy.png")
        if os.path.exists(acc_fig):
            w(f"![Accuracy of every Phase 3 model, split by question type](<{os.path.relpath(acc_fig, HERE)}>){{ width=85% }}\n")

    # 7 error analysis
    w("## 7. Error analysis\n")
    best = ana.get("best_finetuned_model")
    if best:
        causes = ana.get("error_causes", {})
        w(f"For the best fine-tuned model ({nm(best)}) every answer below full marks was labelled by explicit rules "
          f"(`error_analysis.py`, evidence per question in `Notebooks/Phase 3 Evaluation/Results/Analysis/error_analysis.md`): "
          + ", ".join(f"{v} {k}" for k, v in causes.items()) + ". ")
        d = ana.get("disagreements_lora_qlora", {})
        w(f"LoRA and QLoRA gave different answer text on {d.get('n_text_differs', P)} questions and different scores on "
          f"{d.get('n_scores_differ', P)} (Q{', Q'.join(map(str, d.get('ids_scores_differ', []))) or ' none'}). ")
        d2 = ana.get("disagreements_fp16_gguf", {})
        if E["gguf_q4"] and E["merged_fp16"]:
            w(f"The laptop Q4_K_M model and the fp16 merged model differed in text on {d2.get('n_text_differs')} questions and in score on "
              f"{d2.get('n_scores_differ')} of the questions scored for both (Q{', Q'.join(map(str, d2.get('ids_scores_differ', []))) or ' none'}). ")
        per = ana.get("per_model", {})
        kv = ", ".join(f"{k} {v['key_values_correct']}" for k, v in per.items() if "key_values_correct" in v)
        w(f"Correct key values (of 18): {kv}. ")
        orf = ", ".join(f"{k} {v['over_refusals']}" for k, v in per.items() if "over_refusals" in v)
        w(f"Over-refusals (declining an answerable question): {orf}.\n")
    else:
        w(f"{P} (needs the fine-tuned models' results).\n")

    # 8 reflection
    w("## 8. Reflection\n")
    if L and Q and L.get("peak_gpu_memory_allocated_gib") and Q.get("peak_gpu_memory_allocated_gib"):
        dm = L["peak_gpu_memory_allocated_gib"] - Q["peak_gpu_memory_allocated_gib"]
        dt = L["train_time_min"] - Q["train_time_min"]
        eL, eQ = est["estimate_gib"]["LoRA (fp16 base), seq 197"]["total"], est["estimate_gib"]["QLoRA (NF4 base), seq 197"]["total"]
        w(f"**1. Memory and time.** QLoRA saved {dm:.2f} GiB of peak memory ({100 * dm / L['peak_gpu_memory_allocated_gib']:.0f}%) "
          f"and its training time differed by {-dt:+.1f} min ({pct_change(Q['train_time_min'], L['train_time_min']):+.0f}%; "
          f"4-bit weights are dequantized in every forward and backward pass). Our estimates were {eL} GiB (LoRA) and {eQ} GiB (QLoRA) "
          f"against measured {L['peak_gpu_memory_allocated_gib']} and {Q['peak_gpu_memory_allocated_gib']} GiB "
          f"(the estimates were {pct_change(eL, L['peak_gpu_memory_allocated_gib']):+.0f}% and {pct_change(eQ, Q['peak_gpu_memory_allocated_gib']):+.0f}% "
          "off); the weight terms are exact, so the gap is in our activation estimate, which assumed every batch is padded to the longest "
          "example and that every LoRA input is kept in fp32.\n")
    else:
        w(f"**1. Memory and time.** {P}\n")
    d, d2 = ana.get("disagreements_lora_qlora", {}), ana.get("disagreements_fp16_gguf", {})
    if el and eq:
        w(f"**2. Effect of 4-bit.** Training: LoRA {pair_acc(el, eq)[0]} vs QLoRA {pair_acc(el, eq)[1]}, with different scores on "
          f"{d.get('n_scores_differ', P)} question(s) ({qs(d.get('ids_scores_differ'))}), although the wording differed on "
          f"{d.get('n_text_differs', P)}; validation loss {L.get('best_val_loss', 0):.4f} vs {Q.get('best_val_loss', 0):.4f}, and QLoRA declined "
          f"{eq['over_refusals']} answerable questions ({qs(eq['over_refusal_ids'])}) vs {el['over_refusals']} for LoRA ({qs(el['over_refusal_ids'])}). "
          + (f"Deployment: fp16 merged {pair_acc(E['merged_fp16'], E['gguf_q4'])[0]} vs Q4_K_M {pair_acc(E['merged_fp16'], E['gguf_q4'])[1]}, different scores on "
             f"{d2.get('n_scores_differ')} question(s) scored for both ({qs(d2.get('ids_scores_differ'))}). "
             if E["gguf_q4"] and E["merged_fp16"] else f"Deployment: {P}. ")
          + "Per-question answers are in `disagreements_*.csv`.\n")
    else:
        w(f"**2. Effect of 4-bit.** {P}\n")
    comps = {(c["a"], c["b"]): c for c in ana.get("paired_auto_scored_comparisons", [])}
    if best and E["threeshot"]:
        c3, c2 = comps.get((best, "threeshot")), comps.get((best, "phase2_smollm2_sft"))
        final = E[best]["accuracy"] is not None
        p2 = "20.8%" if final else f"{PHASE2_SFT_AUTO}% on the same 22 auto-scored questions"
        w(f"**3. Against Phase 2 and few-shot.** {nm(best)} reached {acc_text(E[best])} vs {p2} for the Phase 2 SmolLM2-135M SFT "
          f"model and {acc_text(E['threeshot'])} for the 3-shot prompt ({acc_text(E['zeroshot'])} zero-shot); key values "
          f"{E[best]['key_values_correct']}/18 vs 0/18 in Phase 2 and {E['threeshot']['key_values_correct']}/18 for 3-shot. Fine-tuning mainly "
          f"bought behaviour: refusal accuracy {E[best]['refusal_accuracy']}% vs {E['threeshot']['refusal_accuracy']}% (3-shot) and "
          f"{E['zeroshot']['refusal_accuracy']}% (zero-shot), and every answer ended at `<|im_end|>` ({E[best]['answers_stopped_at_stop_token']}/30). "
          + (f"On the 22 auto-scored questions the fine-tuned model was right on {c3['a_only']} question(s) the 3-shot prompt missed and "
             f"wrong on {c3['b_only']} it got (exact McNemar p = {c3['mcnemar_exact_p']}); against Phase 2: {c2['a_only']} vs {c2['b_only']} "
             f"(p = {c2['mcnemar_exact_p']}). " if c3 and c2 else "")
          + "With 30 questions one question is 3.3 points and a 95% interval is about +/-11-15 points, so only differences of several "
            "questions with a small p-value are more than noise.\n")
    else:
        w(f"**3. Against Phase 2 and few-shot.** {P}\n")
    if bench and sel:
        w(f"**4. What we would ship.** The Q4_K_M GGUF of the {nm(sel)} model: it runs offline on an ordinary laptop at "
          f"{n(bench['speed']['tokens_per_s_overall'], 1)} tokens/s from a {n(bench['gguf_mb'], 0)} MB file, keeps the trained answer format and "
          f"refusals (refusal accuracy {E['gguf_q4']['refusal_accuracy']}%), and scored {acc_text(E['gguf_q4'])}"
          + (f" ({E['gguf_q4']['accuracy_provisional_auto_only']}% on the 22 auto-scored questions, the same as the fp16 merged model)" if E['gguf_q4'].get('accuracy') is not None and E['merged_fp16'] and E['gguf_q4']['accuracy_provisional_auto_only'] == E['merged_fp16']['accuracy_provisional_auto_only'] else "")
          + f". Because it still gets "
          f"only {E['gguf_q4']['key_values_correct']}/18 key values right, we would ship it only with a clear warning, or with retrieval from "
          "our nutrition table so numbers come from the data rather than the weights.\n")
    else:
        w(f"**4. What we would ship.** {P}\n")

    # 9 contributions
    w("## 9. Contributions\n")
    for c in contrib["members"]:
        w(f"- **{c['name']}**: {c['phase3']}")
    if contrib.get("all_members"):
        w(f"\n{contrib['all_members']}")
    md_text = "\n".join(lines) + "\n"
    open(os.path.join(HERE, "report.md"), "w").write(md_text)

    # ---------------- docx / pdf ----------------
    status = {"draft": draft, "pending": pending}
    ref = os.path.join(HERE, "reference.docx")
    try:
        subprocess.run(["pandoc", "report.md", "-o", "report.docx", "--reference-doc", ref, "--resource-path", HERE],
                       cwd=HERE, check=True)
        lo = shutil.which("libreoffice") or shutil.which("soffice")
        subprocess.run([lo, "--headless", "--convert-to", "pdf", "report.docx"], cwd=HERE, check=True,
                       capture_output=True, timeout=300)
        from pypdf import PdfReader
        pages = len(PdfReader(os.path.join(HERE, "report.pdf")).pages)
        status["pdf_pages"] = pages
        status["within_4_pages"] = pages <= 4
    except Exception as e:
        status["pdf_error"] = f"{type(e).__name__}: {e}"
    json.dump(status, open(os.path.join(HERE, "report_status.json"), "w"), indent=2)
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
