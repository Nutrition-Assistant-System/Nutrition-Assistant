"""Read both graders' sheets, compute agreement, write the final grades and re-score every model.

    python "Notebooks/Phase 3 Evaluation/Code/collect_grades.py"

Final score per answer: the agreed score in resolved.csv if the graders wrote one, else the mean of the two
grades (the Phase 2 practice, e.g. 0 and 0.5 -> 0.25). Agreement = share of answers where both gave the
same grade (overall and per model). Then every results_<key>.csv / metrics_<key>.json is re-scored, so
accuracy becomes final once no grade is pending.
"""
import json, os, sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Phase 3 Shared Code"))
from shared.config import load_config                               # noqa: E402
from shared.evaluate import GRADING_DIR, finalize
from shared.config import rp as result_path, REPO         # noqa: E402

VALID = {"0", "0.5", "1", "0.0", "1.0", ".5"}


def main():
    cfg = load_config()
    g1 = pd.read_csv(os.path.join(GRADING_DIR, "grader_1.csv"), dtype=str).fillna("").set_index("uid")
    g2 = pd.read_csv(os.path.join(GRADING_DIR, "grader_2.csv"), dtype=str).fillna("").set_index("uid")
    for name, g in (("grader_1", g1), ("grader_2", g2)):
        bad = g[(g.grade != "") & ~g.grade.str.strip().isin(VALID)]
        if len(bad):
            raise SystemExit(f"{name}: invalid grades {bad.grade.tolist()} (use 0, 0.5 or 1)")
    rpath = os.path.join(GRADING_DIR, "resolved.csv")
    resolved = pd.read_csv(rpath, dtype=str).fillna("").set_index("uid").final_score.to_dict() if os.path.exists(rpath) else {}
    rows = []
    for uid in g1.index:
        a, b = g1.at[uid, "grade"].strip(), g2.at[uid, "grade"].strip() if uid in g2.index else ""
        final = ""
        if a and b:
            final = str(float(resolved[uid])) if resolved.get(uid, "") else str((float(a) + float(b)) / 2)
        rows.append({"uid": uid, "question_id": g1.at[uid, "question_id"], "grader_1": a, "grader_2": b, "final_score": final,
                     "agree": (float(a) == float(b)) if a and b else "", "resolved": bool(resolved.get(uid, ""))})
    fg = pd.DataFrame(rows)
    fg.to_csv(os.path.join(GRADING_DIR, "final_grades.csv"), index=False)
    both = fg[(fg.grader_1 != "") & (fg.grader_2 != "")]
    key = pd.read_csv(os.path.join(GRADING_DIR, "key.csv"), dtype=str)
    per_model = {}
    for k, grp in key.merge(fg, on="uid").groupby("model_key"):
        gb = grp[(grp.grader_1 != "") & (grp.grader_2 != "")]
        per_model[k] = {"graded_by_both": int(len(gb)), "of": int(len(grp)),
                        "agreement_pct": round(100 * gb.agree.astype(bool).mean(), 1) if len(gb) else None}
    summary = {"unique_answers": int(len(fg)), "graded_by_both": int(len(both)),
               "overall_agreement_pct": round(100 * both.agree.astype(bool).mean(), 1) if len(both) else None,
               "n_resolved_by_discussion": int(fg.resolved.sum()), "per_model": per_model}
    json.dump(summary, open(os.path.join(GRADING_DIR, "agreement.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))
    for k in cfg["models_eval"]:
        p = result_path("eval", f"results_{k}.csv")
        if not os.path.exists(p):
            continue
        res = pd.read_csv(p, dtype={"id": str, "key_answer": str}).fillna({"key_answer": "", "model_answer": ""})
        meta = json.load(open(result_path("eval", f"metrics_{k}.json")))
        keep = {x: meta[x] for x in ("backend", "fewshot_ids", "generated_at", "note", "generation", "system_prompt", "versions") if x in meta}
        _, m = finalize(res, cfg, k, keep)
        print(f"{k}: accuracy {m['accuracy']} | pending {m['n_pending_manual']} | agreement {m['grader_agreement_pct']}")
    export_sheets(cfg)


# One sheet per model in the repository's "Manual Grading Sheets" folder, in the Phase 2 format.
SHEET_NAMES = {"zeroshot": "zeroshot_smol17b", "threeshot": "threeshot_smol17b", "lora": "lora_smol17b",
               "qlora": "qlora_smol17b", "unsloth": "unsloth_smol17b", "merged_fp16": "merged_fp16_smol17b",
               "gguf_q4": "gguf_q4_smol17b"}


def export_sheets(cfg):
    out = os.path.join(REPO, "Manual Grading Sheets")
    for k, name in SHEET_NAMES.items():
        p = result_path("eval", f"results_{k}.csv")
        if not os.path.exists(p):
            continue
        r = pd.read_csv(p, dtype=str).fillna("")
        r = r[r.scoring == "manual"][["id", "question", "expected_answer", "model_answer", "grader_1", "grader_2", "final_score"]]
        r.to_csv(os.path.join(out, f"{name}.csv"), index=False)
        print("wrote", os.path.join("Manual Grading Sheets", f"{name}.csv"))


if __name__ == "__main__":
    main()
