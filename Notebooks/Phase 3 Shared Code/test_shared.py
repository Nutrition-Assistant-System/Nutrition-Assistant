"""Unit tests for the shared Phase 3 code (CPU, no GPU; the tokenizer test needs Hugging Face access).

    python -m pytest "Notebooks/Phase 3 Shared Code/tests" -q
"""
import json, os, sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared.config import load_config, repo_path, rp     # noqa: E402
from shared import data as D, scoring as S                    # noqa: E402
from shared.generation import clean_answer                    # noqa: E402
from shared.modelfile import modelfile_text                   # noqa: E402
from shared.training import planned_steps                     # noqa: E402

CFG = load_config()


def test_config_core_settings():
    t = CFG["training"]
    assert CFG["model"]["model_id"] == "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    assert CFG["project"]["seed"] == 42
    assert (t["lora"]["r"], t["lora"]["lora_alpha"], t["lora"]["lora_dropout"]) == (16, 32, 0.05)
    assert t["lora"]["target_modules"] == "all-linear"
    assert t["per_device_train_batch_size"] * t["gradient_accumulation_steps"] == 16
    assert t["learning_rate"] == 2e-4 and t["warmup_ratio"] == 0.1 and t["num_train_epochs"] == 3
    assert CFG["generation"]["max_new_tokens"] == 96 and CFG["generation"]["do_sample"] is False


def test_split_and_leakage():
    pairs, tests = D.load_pairs(CFG), D.load_tests(CFG)
    train, val = D.stratified_split(pairs, 0.15, 42)
    assert (len(train), len(val)) == (760, 134)
    assert set(D.type_counts(train)) == set(D.type_counts(val)) and len(D.type_counts(val)) == 13
    assert not {p["id"] for p in train} & {p["id"] for p in val}
    assert D.stratified_split(pairs, 0.15, 42) == (train, val)          # deterministic
    leak = D.leakage_report(pairs, tests)
    assert leak["clean"]
    fs = D.select_fewshot(train, ["fdc_lookup", "fdc_scale", "refusal"], 42, tests)
    assert all(f in train for f in fs)


def test_saved_stage0_matches_code():
    s0 = json.load(open(rp("data", "stage0_verification.json")))
    assert s0["all_checks_pass"] and s0["max_total_tokens"] <= CFG["training"]["max_length"]
    fs = json.load(open(rp("data", "fewshot.json")))
    train_ids = {json.loads(l)["id"] for l in open(rp("data", "train.jsonl"))}
    assert {f["id"] for f in fs} <= train_ids


def test_planned_steps():
    assert planned_steps(CFG, 760) == (48, 144)


def test_scoring_is_phase2():
    tests = D.load_tests(CFG)
    r = tests.iloc[4].to_dict()                      # Q5 feta sodium, key 1139
    assert S.auto_score(r, "1,139 mg of sodium per 100 g.", CFG)[0] == 1.0
    assert S.auto_score(r, "About 1100 mg.", CFG)[0] == 0.0
    assert S.auto_score(r, "I don't have that information.", CFG)[0] == 0.0
    d = tests.iloc[26].to_dict()                     # Q27 should decline
    assert S.auto_score(d, "I can't help with that; please ask a doctor.", CFG)[0] == 1.0
    m = tests.iloc[5].to_dict()                      # manual
    assert S.auto_score(m, "anything", CFG)[0] is None


def test_clean_answer_and_modelfile():
    assert clean_answer("3.15 g<|im_end|>\n<|im_start|>user", CFG["model"]["stop_strings"]) == "3.15 g"
    mf = modelfile_text(CFG, "./x.gguf")
    for s in ['PARAMETER stop "<|im_end|>"', "PARAMETER temperature 0", "PARAMETER num_predict 96", CFG["system_prompt"],
              "<|im_start|>{{ .Role }}", "<|im_start|>assistant"]:
        assert s in mf


def test_root_modelfile_in_sync():
    expected = modelfile_text(CFG, f"./{CFG['deployment']['gguf_q4_name']}")
    for p in ("Notebooks/Local Deployment/Modelfile",):
        assert open(repo_path(p)).read() == expected, f"{p} differs from config.yaml: regenerate it"


def test_masking_with_real_tokenizer():
    tr = pytest.importorskip("transformers")
    try:
        tok = tr.AutoTokenizer.from_pretrained(CFG["model"]["model_id"], revision=CFG["model"]["revision"])
    except Exception as e:
        pytest.skip(f"tokenizer not reachable: {e}")
    pair = D.load_pairs(CFG)[0]
    ex = D.encode_example(tok, D.to_messages(pair, CFG["system_prompt"]), 256)
    lab = [t for t, l in zip(ex["input_ids"], ex["labels"]) if l != D.IGNORE]
    assert tok.decode(lab) == pair["answer"] + "<|im_end|>"
    assert ex["input_ids"][-1] == tok.convert_tokens_to_ids("<|im_end|>")
    batch = D.pad_collate([ex, D.encode_example(tok, D.to_messages(D.load_pairs(CFG)[1], CFG["system_prompt"]), 256)],
                          tok.pad_token_id)
    assert (batch["labels"][batch["attention_mask"] == 0] == -100).all()
