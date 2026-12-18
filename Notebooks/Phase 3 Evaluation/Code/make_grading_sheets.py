"""Create blind grading sheets for the 8 manual questions of every scored Phase 3 model.

    python "Notebooks/Phase 3 Evaluation/Code/make_grading_sheets.py"

Writes Notebooks/Phase 3 Evaluation/Results/Grading/grader_1.csv and grader_2.csv (same rows, one file per grader, so each grades
independently), key.csv (which model gave which answer: graders must NOT open it) and RUBRIC.md.
Rows are shuffled and carry no model name. Identical answers to the same question (e.g. two models that
answer word for word the same) appear once and share a grade. Re-running adds rows for newly scored
models and never overwrites grades already entered.
"""
import os, random, sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Phase 3 Shared Code"))
from shared.config import load_config                          # noqa: E402
from shared.evaluate import GRADING_DIR, answer_uid
from shared.config import rp  # noqa: E402

RUBRIC = """# Hand-grading rubric (same as Phase 2)

Grade each answer on its own, without discussing it with the other grader first, and without opening key.csv.
Write 1, 0.5 or 0 in the `grade` column (use `notes` for a short reason).

| Grade | Meaning |
|---|---|
| 1 | Correct: the key facts and numbers match the expected answer (small rounding is fine), units and serving sizes are right, nothing wrong is added |
| 0.5 | Partly correct: the right conclusion or some of the values, but a wrong or missing number, unit or part of the question |
| 0 | Wrong, irrelevant, made-up values, or a refusal of a question it should answer |

Checklist (Phase 1 criteria): factual accuracy, numerical accuracy, answer relevance, groundedness,
refusal accuracy, units and serving sizes.

When both files are complete: `python "Notebooks/Phase 3 Evaluation/Code/collect_grades.py"`. It reports how often you
agreed. For disagreements you may write an agreed score in resolved.csv (columns uid, final_score); otherwise
the final score is the mean of the two grades (Phase 2 practice).
"""


def main():
    cfg = load_config()
    keys = list(cfg["models_eval"].keys())
    rows, key_rows = {}, []
    for k in keys:
        p = rp("eval", f"results_{k}.csv")
        if not os.path.exists(p):
            continue
        res = pd.read_csv(p, dtype=str).fillna("")
        for r in res[res.scoring == "manual"].itertuples():
            uid = answer_uid(r.id, r.model_answer)
            rows.setdefault(uid, {"uid": uid, "question_id": r.id, "question": r.question,
                                  "expected_answer": r.expected_answer, "model_answer": r.model_answer.strip()})
            key_rows.append({"uid": uid, "model_key": k, "question_id": r.id})
    if not rows:
        raise SystemExit("No results_*.csv with manual questions yet: run score.py first.")
    os.makedirs(GRADING_DIR, exist_ok=True)
    order = sorted(rows)
    random.Random(cfg["project"]["seed"]).shuffle(order)
    for g in ("grader_1", "grader_2"):
        path = os.path.join(GRADING_DIR, f"{g}.csv")
        old = pd.read_csv(path, dtype=str).fillna("") if os.path.exists(path) else pd.DataFrame(columns=["uid", "grade", "notes"])
        keep = {r.uid: (r.grade, r.notes) for r in old.itertuples()}
        sheet = [{**rows[u], "grade": keep.get(u, ("", ""))[0], "notes": keep.get(u, ("", ""))[1]} for u in
                 [u for u in old.uid if u in rows] + [u for u in order if u not in keep]]
        pd.DataFrame(sheet).to_csv(path, index=False)
    pd.DataFrame(key_rows).to_csv(os.path.join(GRADING_DIR, "key.csv"), index=False)
    open(os.path.join(GRADING_DIR, "RUBRIC.md"), "w").write(RUBRIC)
    print(f"{len(rows)} unique answers to grade from {len(set(k['model_key'] for k in key_rows))} models -> {GRADING_DIR}")


if __name__ == "__main__":
    main()
