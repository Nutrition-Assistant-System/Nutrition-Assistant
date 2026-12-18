"""Score any Phase 3 model on the 30 test questions (Phase 2 scoring rules, extended with a local API).

Transformers models (Colab GPU):
    python "Notebooks/Phase 3 Evaluation/Code/score.py" --key zeroshot
    python "Notebooks/Phase 3 Evaluation/Code/score.py" --key threeshot --fewshot
    python "Notebooks/Phase 3 Evaluation/Code/score.py" --key lora    --adapter <drive>/lora/best_adapter
    python "Notebooks/Phase 3 Evaluation/Code/score.py" --key qlora   --adapter <drive>/qlora/best_adapter --load-4bit
    python "Notebooks/Phase 3 Evaluation/Code/score.py" --key unsloth --adapter <drive>/unsloth/best_adapter --load-4bit
    python "Notebooks/Phase 3 Evaluation/Code/score.py" --key merged_fp16 --model-path <drive>/merged
Local model through an OpenAI-compatible API (laptop):
    python "Notebooks/Phase 3 Evaluation/Code/score.py" --key gguf_q4 --backend openai \
        --base-url http://localhost:11434/v1 --api-model nutrition-assistant
After hand grading (Step 10 grading sheets), refresh the scores without generating again:
    python "Notebooks/Phase 3 Evaluation/Code/score.py" --key lora --reuse-answers

Every model gets the same system prompt, the same messages, greedy decoding / temperature 0, at most 96
new tokens, the same stop strings and the same scoring functions (loaded from the Phase 2 scoring.py).
Output: the Results/Evaluation folders of each model folder/results_<key>.csv and metrics_<key>.json.
"""
import argparse, datetime, json, os, sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Phase 3 Shared Code"))
from shared.config import load_config, repo_path, set_seed, rp            # noqa: E402
from shared import data as D                                           # noqa: E402
from shared.evaluate import finalize                         # noqa: E402
from shared.generation import HFBackend, OpenAIBackend, answer_questions  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True, help="results name, e.g. zeroshot, threeshot, lora, qlora, unsloth, merged_fp16, gguf_q4")
    ap.add_argument("--backend", choices=["hf", "openai"], default="hf")
    ap.add_argument("--adapter", default=None, help="PEFT adapter folder or Hub repo")
    ap.add_argument("--load-4bit", action="store_true", help="load the base in 4-bit NF4 (for the QLoRA/Unsloth adapters)")
    ap.add_argument("--model-path", default=None, help="a merged model folder instead of the configured base model")
    ap.add_argument("--fewshot", action="store_true", help="add the 3 fixed few-shot examples from step 04")
    ap.add_argument("--base-url", default=None, help="OpenAI-compatible URL (default: config deployment.ollama_base_url)")
    ap.add_argument("--api-model", default=None, help="model name on the local server (default: config deployment.ollama_model_name)")
    ap.add_argument("--reuse-answers", action="store_true", help="re-score the saved answers (after hand grading)")
    ap.add_argument("--limit", type=int, default=None, help="testing only: first N questions")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--note", default="", help="free text saved in the metrics (e.g. laptop name)")
    a = ap.parse_args()

    cfg = load_config()
    set_seed(cfg["project"]["seed"])
    out_dir = a.out_dir
    where = (lambda f: os.path.join(out_dir, f)) if out_dir else (lambda f: rp("eval", f))
    csv = where(f"results_{a.key}.csv")

    if a.reuse_answers:
        res = pd.read_csv(csv, dtype={"id": str, "key_answer": str}).fillna({"key_answer": "", "model_answer": ""})
        meta = json.load(open(where(f"metrics_{a.key}.json")))
        meta = {k: v for k, v in meta.items() if k in ("backend", "fewshot_ids", "generated_at", "note", "generation", "system_prompt")}
    else:
        tests = D.load_tests(cfg)                       # stops if the test set changed
        if a.limit:
            tests = tests.head(a.limit)
        fewshot = json.load(open(repo_path(f"{cfg['data']['out_dir']}/fewshot.json"))) if a.fewshot else None
        if a.backend == "hf":
            backend = HFBackend(cfg, model_path=a.model_path, adapter=a.adapter, load_4bit=a.load_4bit)
        else:
            backend = OpenAIBackend(cfg, a.base_url or cfg["deployment"]["ollama_base_url"],
                                    a.api_model or cfg["deployment"]["ollama_model_name"])
        print(f"== {a.key}: {backend.description}")
        rows = answer_questions(backend, tests, cfg["system_prompt"], fewshot)
        res = pd.DataFrame(rows)
        meta = {"backend": backend.description, "fewshot_ids": [f["id"] for f in fewshot] if fewshot else [],
                "generated_at": datetime.datetime.now().isoformat(timespec="seconds"), "note": a.note,
                "generation": cfg["generation"], "system_prompt": cfg["system_prompt"],
                "limited_to_first_n": a.limit}
        try:
            from shared.training import versions
            meta["versions"] = versions()
        except Exception:
            pass
    res, m = finalize(res, cfg, a.key, meta, out_dir)
    acc = f"{m['accuracy']}%" if m["accuracy"] is not None else f"pending ({m['n_pending_manual']} hand grades)"
    print(f"{a.key}: accuracy {acc} | auto-scored {m['accuracy_provisional_auto_only']}% of {m['n_auto_scored']} | "
          f"key values {m['key_values_correct']}/{m['key_values_total']} | refusal {m['refusal_accuracy']}% | "
          f"stopped at <|im_end|> {m['answers_stopped_at_stop_token']}/{m['n_questions']} | mean latency {m['mean_latency_s']} s")


if __name__ == "__main__":
    main()
