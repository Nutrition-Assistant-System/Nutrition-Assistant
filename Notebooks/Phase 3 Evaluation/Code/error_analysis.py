"""Step 12: error analysis of the best fine-tuned model, LoRA-vs-QLoRA and fp16-vs-GGUF disagreements, and the
cross-model analysis (key values, refusals, numerical accuracy, few-shot vs fine-tuning, test-set noise).

    python "Notebooks/Phase 3 Evaluation/Code/error_analysis.py"

Every wrong or partly wrong answer of the best fine-tuned model gets ONE cause, assigned by explicit rules in
this order, each with the evidence that triggered it:
  format          did not stop at <|im_end|> within 96 tokens, or the answer echoes the question instead of answering
  refusal error   declined an answerable question, or answered a should-decline question
  forgetting      the untuned model (zero-shot) scored higher on this question than the fine-tuned model
  memorization    the answer copies the wording (word Jaccard >= 0.6, numbers masked) AND every value it produced
                  (numbers not in the question, ignoring "100") from one TRAINING answer about a different food
  missing knowledge  otherwise: right format and intent, but the value is wrong; the test foods are not in the
                  training data (Step 04), so reusing the trained sentence template is format learning, not memorization
Rules can only use what is saved; a cause that needs more evidence than the rule has is not claimed.
Writes Notebooks/Phase 3 Evaluation/Results/Analysis/error_analysis.md, error_analysis_best.csv, disagreements_lora_qlora.csv,
disagreements_fp16_gguf.csv, disagreements_adapter_gguf.csv, analysis_summary.json.
"""
import json, math, os, re, sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Phase 3 Shared Code"))
from shared.config import load_config, rp, repo_path, REPO      # noqa: E402
from shared import scoring as S                                       # noqa: E402

PHASE2_SFT = os.path.join(REPO, "Notebooks", "Supervised Fine-Tuning", "SmolLM2", "Results", "Evaluation", "results_sft.csv")
PHASE2_GRADES = os.path.join(REPO, "Manual Grading Sheets", "sft_smol.csv")


def load_res(key):
    p = rp("eval", f"results_{key}.csv")
    if not os.path.exists(p):
        return None
    return pd.read_csv(p, dtype={"id": str, "key_answer": str}).fillna({"model_answer": "", "key_answer": ""}).set_index("id", drop=False)


def words(s):
    return set(re.sub(r"\d+(?:\.\d+)?", "<n>", S.normalise(s)).replace("(", " ").replace(")", " ").split())


def nearest_train(answer, train):
    w = words(answer)
    best = max(train, key=lambda t: len(w & t["_w"]) / max(1, len(w | t["_w"])))
    return best, round(len(w & best["_w"]) / max(1, len(w | best["_w"])), 3)


def numeric_closeness(answer, key_answer):
    """Smallest relative error between any number in the answer and any accepted key value."""
    keys = [float(k) for k in re.findall(r"\d+(?:\.\d+)?", S.normalise(key_answer))]
    nums = [float(n) for n in S.numbers(answer)]
    if not keys or not nums:
        return None
    return round(min(abs(n - k) / k for n in nums for k in keys if k), 4)


def sign_test(b, c):
    """Exact two-sided McNemar (binomial) p-value for b vs c discordant questions."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return round(min(1.0, 2 * p), 4)


def score_col(df):
    return df.final_score.astype(float)


def classify(r, base_row, train, cfg):
    ans, q = r.model_answer, r.question
    dec = S.declined(ans, cfg)
    if r.should_decline == "yes" and not dec:
        return "refusal error", "should decline (out of scope or value not in the database) but answered"
    if r.should_decline != "yes" and dec:
        return "refusal error", "declined a question that the data can answer"
    if str(r.stopped_at_stop_token).lower() != "true":
        return "format", f"did not emit <|im_end|> within 96 tokens ({r.new_tokens} tokens), answer runs on"
    qn, an = S.normalise(q), S.normalise(ans)
    if len(qn) > 25 and an.startswith(qn[:max(25, len(qn) // 2)]):
        return "format", "the answer starts by repeating the question"
    if base_row is not None and pd.notna(base_row.final_score) and pd.notna(r.final_score) and float(base_row.final_score) > float(r.final_score):
        return "forgetting", (f"the untuned zero-shot model scored {base_row.final_score} on this question "
                              f"(answer: {base_row.model_answer[:90]!r}), the fine-tuned model {r.final_score}")
    near, j = nearest_train(ans, train)                      # nearest training answer by wording (numbers masked)
    own = S.numbers(ans) - S.numbers(q) - {"100"}           # values the model produced itself
    copied = bool(own) and own <= S.numbers(near["answer"])
    if copied and j >= 0.6:
        return "memorization", (f"copies the wording AND the value(s) {sorted(own)} of training pair {near['id']} "
                                f"({near['type']}, about another food): {near['answer'][:110]!r}")
    close = numeric_closeness(ans, r.key_answer) if r.scoring == "key_match" else None
    ev = "right answer form and intent, wrong value" + (f" (closest number {close * 100:.0f}% off the key value)" if close is not None else "")
    ev += (f"; it reuses the sentence template of training pair {near['id']} (Jaccard {j}, numbers masked) but not its value, "
           "and no training pair is about this food (Step 04 leakage check), so the value is not in the training data")
    return "missing knowledge", ev


def disagreements(a, b, ka, kb):
    rows = []
    if a is None or b is None:
        return pd.DataFrame()
    for i in a.index:
        sa, sb = a.at[i, "final_score"], b.at[i, "final_score"]
        # only questions scored for both models count (a hand grade pending on one side is not a difference)
        diff_score = not (pd.isna(sa) or pd.isna(sb)) and float(sa) != float(sb)
        diff_text = a.at[i, "model_answer"].strip() != b.at[i, "model_answer"].strip()
        if diff_score or diff_text:
            rows.append({"id": i, "question": a.at[i, "question"], "expected_answer": a.at[i, "expected_answer"],
                         f"{ka}_answer": a.at[i, "model_answer"], f"{ka}_score": sa,
                         f"{kb}_answer": b.at[i, "model_answer"], f"{kb}_score": sb,
                         "scores_differ": bool(diff_score), "text_differs": bool(diff_text),
                         "explanation": explain(a.loc[i], b.loc[i], ka, kb)})
    return pd.DataFrame(rows)


def explain(ra, rb, ka, kb):
    xa, xb = S.numbers(ra.model_answer), S.numbers(rb.model_answer)
    da, db = S.declined(ra.model_answer, CFG), S.declined(rb.model_answer, CFG)
    if da != db:
        return f"{ka if da else kb} declines, the other answers"
    if xa != xb:
        return f"different numbers: {ka} {sorted(xa)} vs {kb} {sorted(xb)}"
    return "same numbers and intent, different wording"


CFG = None


def cell(text):
    """Text safe for one Markdown table cell."""
    return " ".join(str(text).split()).replace("|", "\\|")


def main():
    global CFG
    cfg = CFG = load_config()
    keys = ["zeroshot", "threeshot", "lora", "qlora", "unsloth", "merged_fp16", "gguf_q4"]
    R = {k: load_res(k) for k in keys}
    M = {k: json.load(open(rp("eval", f"metrics_{k}.json"))) for k in keys if R[k] is not None}
    summary = {"available": [k for k in keys if R[k] is not None]}

    # ---- per-model analysis ------------------------------------------------------------------
    per = {}
    for k, df in R.items():
        if df is None:
            continue
        km = df[df.scoring == "key_match"]
        close = [numeric_closeness(a, ka) for a, ka in zip(km.model_answer, km.key_answer)]
        per[k] = {"accuracy": M[k]["accuracy"], "accuracy_auto_only": M[k]["accuracy_provisional_auto_only"],
                  "refusal_accuracy": M[k]["refusal_accuracy"],
                  "key_values_correct": f"{M[k]['key_values_correct']}/18",
                  "key_values_within_5pct": sum(1 for c in close if c is not None and c <= 0.05),
                  "key_values_within_20pct": sum(1 for c in close if c is not None and c <= 0.20),
                  "key_questions_with_no_number": sum(1 for c in close if c is None),
                  "over_refusals": M[k]["over_refusals"], "over_refusal_ids": M[k]["over_refusal_ids"],
                  "missed_refusals": M[k]["missed_refusals"], "missed_refusal_ids": M[k]["missed_refusal_ids"],
                  "stopped_at_im_end": f"{M[k]['answers_stopped_at_stop_token']}/30", "status": M[k]["status"]}
    per["phase2_smollm2_sft"] = {"accuracy": 20.8, "refusal_accuracy": 100.0, "key_values_correct": "0/18", "status": "as reported in Phase 2"}
    summary["per_model"] = per

    # ---- best fine-tuned model ---------------------------------------------------------------
    ft = [k for k in ("lora", "qlora", "unsloth") if k in M]
    best = None
    ch_path = rp("eval", "deployment_choice.json")
    choice = json.load(open(ch_path)) if os.path.exists(ch_path) else {}
    if ft:
        sc = lambda k: (M[k]["accuracy"] if M[k]["accuracy"] is not None else M[k]["accuracy_provisional_auto_only"], M[k]["refusal_accuracy"])
        best = choice.get("selected") if choice.get("selected") in ft else max(ft, key=sc)
    summary["best_finetuned_model"] = best
    ea = pd.DataFrame()
    if best:
        train = [json.loads(l) for l in open(repo_path(f"{cfg['data']['out_dir']}/train.jsonl"))]
        train = [{"id": t["id"], "type": t["type"], "answer": t["messages"][-1]["content"]} for t in train]
        for t in train:
            t["_w"] = words(t["answer"])
        df, base = R[best], R["zeroshot"]
        rows = []
        for r in df.itertuples():
            pending = pd.isna(r.final_score)
            if not pending and float(r.final_score) >= 1:
                continue
            cat, ev = ("pending hand grade", "manual question not graded yet") if pending else \
                classify(r, base.loc[r.id] if base is not None else None, train, cfg)
            rows.append({"id": r.id, "scoring": r.scoring, "question": r.question, "expected_answer": r.expected_answer,
                         "model_answer": r.model_answer, "score": r.final_score, "cause": cat, "evidence": ev})
        ea = pd.DataFrame(rows)
        ea.to_csv(rp("analysis", "error_analysis_best.csv"), index=False)
        summary["error_causes"] = ea.cause.value_counts().to_dict() if len(ea) else {}

    # ---- disagreements -----------------------------------------------------------------------
    d1 = disagreements(R["lora"], R["qlora"], "lora", "qlora")
    d2 = disagreements(R["merged_fp16"], R["gguf_q4"], "fp16", "gguf")
    sel = choice.get("selected")
    d3 = disagreements(R.get(sel) if sel else None, R["gguf_q4"], sel or "adapter", "gguf")
    for name, d in (("lora_qlora", d1), ("fp16_gguf", d2), ("adapter_gguf", d3)):
        if len(d):
            d.to_csv(rp("analysis", f"disagreements_{name}.csv"), index=False)
        summary[f"disagreements_{name}"] = {"n_text_differs": int(d.text_differs.sum()) if len(d) else 0,
                                           "n_scores_differ": int(d.scores_differ.sum()) if len(d) else 0,
                                           "ids_scores_differ": d[d.scores_differ].id.tolist() if len(d) else []}

    # ---- paired comparisons on the 22 auto-scored questions (noise check) ---------------------
    def paired(ka, kb, A=None, B=None):
        A = A if A is not None else R.get(ka)
        B = B if B is not None else R.get(kb)
        if A is None or B is None:
            return None
        auto = A.index[A.scoring != "manual"]
        a, b = A.loc[auto].auto_score.astype(float), B.loc[auto].auto_score.astype(float)
        wins, losses = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
        return {"a": ka, "b": kb, "a_correct": int(a.sum()), "b_correct": int(b.sum()), "a_only": wins, "b_only": losses,
                "mcnemar_exact_p": sign_test(wins, losses),
                "difference_pp_of_30": round(100 * (a.sum() - b.sum()) / 30, 1)}
    p2 = pd.read_csv(PHASE2_SFT, dtype={"id": str}).set_index("id", drop=False) if os.path.exists(PHASE2_SFT) else None
    comps = []
    if best:
        for other in ("threeshot", "zeroshot"):
            comps.append(paired(best, other))
        comps.append(paired(best, "phase2_smollm2_sft", B=p2))
    comps.append(paired("threeshot", "zeroshot"))
    comps.append(paired("lora", "qlora"))
    comps.append(paired("merged_fp16", "gguf_q4"))
    summary["paired_auto_scored_comparisons"] = [c for c in comps if c]
    summary["noise_note"] = ("One question = 3.33 percentage points of accuracy. With 30 questions a 95% binomial interval around "
                             "an accuracy p is roughly +/- 1.96*sqrt(p(1-p)/30), i.e. about +/- 15 points near 50% and +/- 11 points "
                             "near 20%; differences of one or two questions are within noise. The exact McNemar test on the 22 "
                             "auto-scored questions is reported for each pair.")
    json.dump(summary, open(rp("analysis", "analysis_summary.json"), "w"), indent=2, default=str)

    # ---- markdown ----------------------------------------------------------------------------
    L = ["# Phase 3 error analysis", ""]
    if not best:
        L.append("**Pending:** no fine-tuned model has been scored yet. Run step 10 first; this file is regenerated from the results.")
    else:
        L += [f"Best fine-tuned model: **{best.upper()}** ({M[best]['status']}). Causes assigned by the rules in "
              "`Notebooks/Phase 3 Evaluation/Code/error_analysis.py`, with the evidence each rule used.", "",
              "| Q | Type | Score | Cause | Evidence | Answer |", "|---|---|---|---|---|---|"]
        for r in ea.itertuples():
            L.append(f"| {r.id} | {r.scoring} | {r.score} | {r.cause} | {cell(r.evidence)} | {cell(r.model_answer[:140])} |")
        L += ["", f"Cause counts: {summary.get('error_causes')}", ""]
    for title, name, d in (("LoRA vs QLoRA", "lora_qlora", d1), ("fp16 merged vs Q4_K_M GGUF (laptop)", "fp16_gguf", d2),
                           (f"{(sel or 'adapter').upper()} adapter vs Q4_K_M GGUF", "adapter_gguf", d3)):
        L += [f"## {title}", ""]
        if not len(d):
            L.append("Pending (one of the two models has not been scored) or no differences." if not all(
                x is not None for x in ([R["lora"], R["qlora"]] if name == "lora_qlora" else [R["merged_fp16"], R["gguf_q4"]])) else
                     "No question differs.")
            L.append("")
            continue
        cols = [c for c in d.columns if c.endswith("_answer") and c != "expected_answer"]
        scs = [c for c in d.columns if c.endswith("_score")]
        L += [f"{int(d.scores_differ.sum())} questions with different scores, {int(d.text_differs.sum())} with different answer text.", "",
              f"| Q | Question | Expected | {cols[0]} ({scs[0]}) | {cols[1]} ({scs[1]}) | Explanation |", "|---|---|---|---|---|---|"]
        for r in d.itertuples(index=False):
            rr = r._asdict()
            L.append(f"| {rr['id']} | {cell(rr['question'])} | {cell(rr['expected_answer'])} | {cell(str(rr[cols[0]])[:160])} ({rr[scs[0]]}) | "
                     f"{cell(str(rr[cols[1]])[:160])} ({rr[scs[1]]}) | {cell(rr['explanation'])} |")
        L.append("")
    L += ["## Across models", "", "| Model | Accuracy | Auto-scored (22) | Refusal | Key values | within 5% | Over-refusals | Missed refusals |",
          "|---|---|---|---|---|---|---|---|"]
    for k, v in per.items():
        L.append(f"| {k} | {v.get('accuracy') if v.get('accuracy') is not None else 'pending'} | {v.get('accuracy_auto_only', '—')} | "
                 f"{v.get('refusal_accuracy')} | {v.get('key_values_correct')} | {v.get('key_values_within_5pct', '—')} | "
                 f"{v.get('over_refusals', '—')} | {v.get('missed_refusals', '—')} |")
    L += ["", "Paired comparisons on the 22 auto-scored questions (exact McNemar):", ""]
    for c in summary["paired_auto_scored_comparisons"]:
        L.append(f"- {c['a']} vs {c['b']}: {c['a_correct']} vs {c['b_correct']} correct, {c['a_only']} only-{c['a']}, "
                 f"{c['b_only']} only-{c['b']}, p = {c['mcnemar_exact_p']}")
    L += ["", summary["noise_note"]]
    open(rp("analysis", "error_analysis.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[:60]))


if __name__ == "__main__":
    main()
