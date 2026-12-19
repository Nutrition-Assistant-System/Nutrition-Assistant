"""Scoring a results table and attaching the human grades (shared by score.py and collect_grades.py)."""
import hashlib, json, os

import pandas as pd

from . import scoring as S
from .config import rp

GRADING_DIR = rp("grading")


def answer_uid(qid, answer):
    """Blind id for one (question, answer text): identical answers from different models share a grade."""
    return hashlib.sha256(f"{qid}\x00{str(answer).strip()}".encode()).hexdigest()[:10]


def load_final_grades():
    p = os.path.join(GRADING_DIR, "final_grades.csv")
    if not os.path.exists(p):
        return {}
    g = pd.read_csv(p, dtype=str).fillna("")
    return {r.uid: r for r in g.itertuples()}


def score_table(res, cfg, grades=None):
    """Auto-score every row (Phase 2 rules); fill manual rows from the human grades when both graders
    have graded the exact same answer text. Returns (res, grade_stats)."""
    grades = load_final_grades() if grades is None else grades
    res = res.copy()
    res["model_answer"] = res["model_answer"].fillna("").astype(str)
    scored = [S.auto_score(r, r["model_answer"], cfg) for r in res.to_dict("records")]
    res["auto_score"] = [s for s, _, _ in scored]
    res["auto_reason"] = [w for _, w, _ in scored]
    res["score_source"] = [s for _, _, s in scored]
    res["final_score"] = res["auto_score"]
    res["grade_uid"] = [answer_uid(i, a) if s == "manual" else "" for i, a, s in zip(res.id, res.model_answer, res.scoring)]
    res["grader_1"] = pd.Series([None] * len(res), index=res.index, dtype=object)
    res["grader_2"] = pd.Series([None] * len(res), index=res.index, dtype=object)
    res["final_score"] = pd.to_numeric(res["final_score"], errors="coerce").astype(float)
    agree, n_both = [], 0
    for idx in res.index[res.scoring == "manual"]:
        g = grades.get(res.at[idx, "grade_uid"])
        if g is None or g.grader_1 == "" or g.grader_2 == "":
            res.at[idx, "auto_reason"] = "pending: needs two independent hand grades"
            continue
        n_both += 1
        g1, g2 = float(g.grader_1), float(g.grader_2)
        agree.append(g1 == g2)
        res.at[idx, "grader_1"], res.at[idx, "grader_2"] = g1, g2
        res.at[idx, "final_score"] = float(g.final_score)
        res.at[idx, "score_source"] = "human"
        res.at[idx, "auto_reason"] = "hand graded"
    stats = {"n_graded_by_both": n_both,
             "grader_agreement_pct": round(100 * sum(agree) / len(agree), 1) if agree else None,
             "grader_agreement_count": f"{sum(agree)}/{len(agree)}" if agree else None}
    return res, stats


def finalize(res, cfg, key, meta, out_dir=None):
    """Score, summarise and write results_<key>.csv and metrics_<key>.json."""
    where = (lambda f: os.path.join(out_dir, f)) if out_dir else (lambda f: rp("eval", f))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    res, gstats = score_table(res, cfg)
    m = S.summarise(res, cfg)
    m.update(gstats)
    m.update({"model_key": key,
              "label": cfg["models_eval"].get(key, {}).get("label", key),
              "method": cfg["models_eval"].get(key, {}).get("method", ""),
              "answers_stopped_at_stop_token": int(res.stopped_at_stop_token.astype(str).str.lower().eq("true").sum()),
              "mean_new_tokens": round(float(pd.to_numeric(res.new_tokens, errors="coerce").mean()), 1),
              "status": "complete" if m["n_pending_manual"] == 0 else "pending human grading"})
    m.update(meta)
    res.to_csv(where(f"results_{key}.csv"), index=False)
    json.dump(m, open(where(f"metrics_{key}.json"), "w"), indent=2, default=str)
    return res, m
