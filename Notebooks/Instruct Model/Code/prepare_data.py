"""Step 04: convert the Phase 2 SFT pairs to the messages format, split them, check for test leakage,
pick the few-shot examples and verify tokenisation, loss masks and EOS with the REAL SmolLM2 tokenizer.

    python "Notebooks/Instruct Model/Code/prepare_data.py"

Needs only `transformers` (tokenizer) and network access to Hugging Face; no GPU.
Outputs (Notebooks/Instruct Model/Results/Data/):
    train.jsonl, val.jsonl          messages format (+ id, type, source)
    fewshot.json                    the 3 fixed few-shot examples (train split only)
    split_report.json               counts per type in each split
    leakage_report.json             exact / identifier / near-duplicate checks against the 30 test questions
    token_lengths.csv               tokens per example with the real tokenizer
    stage0_verification.json        every check with PASS/FAIL, tokenizer facts, max_length decision
    masking_example.txt             one example, token by token, with its label
"""
import json, os, sys, hashlib, platform

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Phase 3 Shared Code"))
from shared.config import load_config, repo_path, set_seed          # noqa: E402
from shared import data as D                                         # noqa: E402


def main():
    cfg = load_config()
    seed = cfg["project"]["seed"]
    set_seed(seed)
    out = repo_path(cfg["data"]["out_dir"])
    os.makedirs(out, exist_ok=True)
    checks = {}

    pairs = D.load_pairs(cfg)
    tests = D.load_tests(cfg)                       # stops if the test fingerprint changed
    checks["n_pairs == 894"] = len(pairs) == cfg["data"]["expected_n_pairs"]
    checks["13 pair types"] = len(D.type_counts(pairs)) == cfg["data"]["expected_n_types"]
    checks["30 test questions, fingerprint unchanged"] = len(tests) == 30

    # ---- split ------------------------------------------------------------------------------
    train, val = D.stratified_split(pairs, cfg["data"]["val_fraction"], seed)
    exp = cfg["data"]["expected_split"]
    checks["split 760 / 134"] = (len(train), len(val)) == (exp["train"], exp["val"])
    tc, vc = D.type_counts(train), D.type_counts(val)
    checks["all 13 types in both splits"] = len(tc) == 13 and len(vc) == 13
    checks["train and val disjoint"] = not ({p["id"] for p in train} & {p["id"] for p in val})
    split_report = {"seed": seed, "val_fraction": cfg["data"]["val_fraction"], "n_train": len(train), "n_val": len(val),
                    "by_type": {t: {"total": tc[t] + vc[t], "train": tc[t], "val": vc[t]} for t in sorted(tc)}}
    json.dump(split_report, open(f"{out}/split_report.json", "w"), indent=2)

    # ---- leakage ----------------------------------------------------------------------------
    leak = D.leakage_report(pairs, tests)
    json.dump(leak, open(f"{out}/leakage_report.json", "w"), indent=2)
    checks["no test question in SFT pairs (exact)"] = not leak["exact_question_matches"]
    checks["no test food/product identifier in SFT pairs"] = not leak["identifier_overlaps"]

    # ---- few-shot ---------------------------------------------------------------------------
    fs = D.select_fewshot(train, cfg["data"]["fewshot"]["types"], seed, tests)
    checks["few-shot examples from train split only"] = all(f["id"] in {p["id"] for p in train} for f in fs)
    json.dump([{"id": f["id"], "type": f["type"], "question": f["question"], "answer": f["answer"], "source": f["source"]}
               for f in fs], open(f"{out}/fewshot.json", "w"), indent=2, ensure_ascii=False)

    # ---- messages files ---------------------------------------------------------------------
    sp = cfg["system_prompt"]
    for name, items in [("train", train), ("val", val)]:
        with open(f"{out}/{name}.jsonl", "w", encoding="utf-8") as f:
            for p in items:
                f.write(json.dumps({"id": p["id"], "type": p["type"], "source": p["source"],
                                    "messages": D.to_messages(p, sp)}, ensure_ascii=False) + "\n")

    # ---- real tokenizer ---------------------------------------------------------------------
    import transformers
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["model"]["model_id"], revision=cfg["model"]["revision"])
    eos = cfg["model"]["eos_token"]
    eos_id = tok.convert_tokens_to_ids(eos)
    tokfacts = {"class": type(tok).__name__, "vocab_size": len(tok), "eos_token": tok.eos_token,
                "eos_token_id": tok.eos_token_id, "pad_token": tok.pad_token, "pad_token_id": tok.pad_token_id,
                "bos_token": tok.bos_token, "im_end_id": eos_id, "im_start_id": tok.convert_tokens_to_ids("<|im_start|>"),
                "chat_template_sha256": hashlib.sha256(tok.chat_template.encode()).hexdigest()}
    checks["tokenizer EOS is <|im_end|>"] = tok.eos_token == eos
    checks["chat template is ChatML"] = "<|im_start|>" in tok.chat_template and "<|im_end|>" in tok.chat_template

    rows, too_long, mask_ok, eos_ok = [], [], True, True
    max_len = cfg["training"]["max_length"]
    for split, items in [("train", train), ("val", val)]:
        for p in items:
            ex = D.encode_example(tok, D.to_messages(p, sp), max_length=10 ** 6, eos_token=eos)
            n = len(ex["input_ids"])
            n_lab = sum(l != D.IGNORE for l in ex["labels"])
            # the labelled tokens must decode to exactly the answer followed by <|im_end|>
            lab_text = tok.decode([t for t, l in zip(ex["input_ids"], ex["labels"]) if l != D.IGNORE])
            mask_ok &= lab_text == p["answer"] + eos
            eos_ok &= ex["input_ids"][-1] == eos_id and ex["labels"][-1] == eos_id
            rows.append({"split": split, "id": p["id"], "type": p["type"], "total_tokens": n,
                         "prompt_tokens": n - n_lab, "answer_tokens_incl_eos": n_lab})
            if n > max_len:
                too_long.append(p["id"])
    import pandas as pd
    lens = pd.DataFrame(rows)
    lens.to_csv(f"{out}/token_lengths.csv", index=False)
    checks["labels = answer + <|im_end|> only (assistant-only loss), all examples"] = bool(mask_ok)
    checks["every example ends with labelled <|im_end|>"] = bool(eos_ok)
    checks[f"no example longer than max_length={max_len}"] = not too_long

    # system prompt + few-shot prompt length for the 3-shot baseline (inference only)
    fs_len = max(len(D._ids(tok.apply_chat_template(D.prompt_messages(q, sp, fs), tokenize=True, add_generation_prompt=True)))
                 for q in tests["question"])

    # ---- masking example --------------------------------------------------------------------
    ex = D.encode_example(tok, D.to_messages(train[0], sp), max_length=max_len, eos_token=eos)
    with open(f"{out}/masking_example.txt", "w", encoding="utf-8") as f:
        f.write(f"Pair id {train[0]['id']} ({train[0]['type']}); label -100 = not in the loss\n")
        f.write("Full text given to the model:\n" + tok.decode(ex["input_ids"]) + "\n\n")
        f.write(f"{'pos':>4}  {'token_id':>8}  {'label':>8}  token\n")
        for i, (t, l) in enumerate(zip(ex["input_ids"], ex["labels"])):
            f.write(f"{i:>4}  {t:>8}  {l:>8}  {tok.convert_ids_to_tokens(t)!r}\n")

    stats = {s: {k: int(v) for k, v in g.total_tokens.describe()[["min", "max"]].items()} |
             {"mean": round(float(g.total_tokens.mean()), 1), "p95": int(g.total_tokens.quantile(0.95))}
             for s, g in lens.groupby("split")}
    report = {
        "python": platform.python_version(), "transformers": transformers.__version__,
        "model_id": cfg["model"]["model_id"], "revision": cfg["model"]["revision"],
        "system_prompt": sp, "system_prompt_tokens": len(tok(sp)["input_ids"]),
        "tokenizer": tokfacts,
        "token_lengths": stats,
        "max_total_tokens": int(lens.total_tokens.max()),
        "max_length_config": max_len,
        "max_length_decision": (f"max_length={max_len} kept: the longest example has {int(lens.total_tokens.max())} tokens "
                                f"(system prompt + question + answer + <|im_end|>), so nothing is truncated."
                                if not too_long else f"max_length={max_len} is too short for {len(too_long)} examples: raise it."),
        "examples_longer_than_max_length": too_long,
        "threeshot_prompt_max_tokens": int(fs_len),
        "fewshot_ids": [f["id"] for f in fs],
        "split": {"train": len(train), "val": len(val)},
        "checks": {k: ("PASS" if v else "FAIL") for k, v in checks.items()},
    }
    report["all_checks_pass"] = all(checks.values())
    json.dump(report, open(f"{out}/stage0_verification.json", "w"), indent=2, ensure_ascii=False)
    for k, v in report["checks"].items():
        print(f"[{v}] {k}")
    print(report["max_length_decision"])
    if not report["all_checks_pass"]:
        raise SystemExit("step 04 verification FAILED: see stage0_verification.json")


if __name__ == "__main__":
    main()
