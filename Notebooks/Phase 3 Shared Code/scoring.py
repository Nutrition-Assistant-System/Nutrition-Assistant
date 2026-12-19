"""Phase 3 scoring = the Phase 2 scoring module, unchanged, plus Phase 3 summary fields.

The Phase 2 rules live in Notebooks/Supervised Fine-Tuning/SmolLM2/Code/src/scoring.py. They are
loaded from that file (not copied) so both phases score answers with exactly the same code:
  key_match (18): 1 if a key value appears in the normalised answer; a declined answer scores 0
  decline   (4):  1 if the answer matches a decline pattern
  manual    (8):  two human graders, 1 / 0.5 / 0; pending until graded (never counted as 0)
"""
import importlib.util, os

from .config import REPO

PHASE2_SCORING = os.path.join(REPO, "Notebooks", "Supervised Fine-Tuning", "SmolLM2", "Code", "src", "scoring.py")
_spec = importlib.util.spec_from_file_location("phase2_scoring", PHASE2_SCORING)
_p2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_p2)

test_fingerprint = _p2.test_fingerprint
normalise = _p2.normalise
numbers = _p2.numbers
declined = _p2.declined
auto_score = _p2.auto_score
summarise_phase2 = _p2.summarise


def summarise(results, cfg):
    """Phase 2 metrics plus the Phase 3 analysis fields. `results` must have the Phase 2 columns
    (scoring, should_decline, difficulty, auto_score, final_score, latency_s, model_answer)."""
    m = summarise_phase2(results)
    km = results[results.scoring == "key_match"]
    answerable = results[results.should_decline != "yes"]
    dec = results[results.should_decline == "yes"]
    is_dec = results.model_answer.apply(lambda a: bool(declined(a, cfg)))
    m.update({
        "key_values_correct": int(km.auto_score.astype(float).sum()),
        "key_values_total": int(len(km)),
        "declines_correct": int(dec.auto_score.astype(float).sum()),
        "declines_total": int(len(dec)),
        "over_refusals": int(is_dec[answerable.index].sum()),          # declined an answerable question
        "over_refusal_ids": [str(i) for i in answerable[is_dec[answerable.index]].id],
        "missed_refusals": int((~is_dec[dec.index]).sum()),            # answered a should-decline question
        "missed_refusal_ids": [str(i) for i in dec[~is_dec[dec.index]].id],
        "total_score": None if m["n_pending_manual"] else round(float(results.final_score.astype(float).sum()), 2),
    })
    return m
