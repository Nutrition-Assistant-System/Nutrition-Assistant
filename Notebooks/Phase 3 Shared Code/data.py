"""Phase 3 data: messages format, native ChatML encoding with assistant-only labels, stratified
split, test-leakage checks and the fixed few-shot examples."""
import json, math, random, re
from collections import Counter, defaultdict

import pandas as pd

from .config import repo_path

IGNORE = -100


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------
def load_pairs(cfg):
    with open(repo_path(cfg["data"]["sft_pairs"]), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_tests(cfg):
    from .scoring import test_fingerprint
    df = pd.read_csv(repo_path(cfg["data"]["test_questions"]), dtype=str).fillna("")
    fp = test_fingerprint(df)
    if fp != cfg["data"]["test_fingerprint"]:
        raise SystemExit(f"STOP: the test set has changed (fingerprint {fp} != config).")
    return df


# ---------------------------------------------------------------------------------------------
# Messages and chat template
# ---------------------------------------------------------------------------------------------
def to_messages(pair, system_prompt):
    """One SFT pair -> the messages format used by apply_chat_template."""
    return [{"role": "system", "content": system_prompt},
            {"role": "user", "content": pair["question"]},
            {"role": "assistant", "content": pair["answer"]}]


def prompt_messages(question, system_prompt, fewshot=None):
    """Messages for inference: system prompt, optional few-shot turns, then the question."""
    msgs = [{"role": "system", "content": system_prompt}]
    for ex in fewshot or []:
        msgs += [{"role": "user", "content": ex["question"]},
                 {"role": "assistant", "content": ex["answer"]}]
    msgs.append({"role": "user", "content": question})
    return msgs


def _ids(x):
    """apply_chat_template(tokenize=True) returns a list in older transformers and a BatchEncoding in v5."""
    if isinstance(x, dict) or hasattr(x, "keys"):
        x = x["input_ids"]
    return list(x)


def encode_example(tok, messages, max_length, eos_token="<|im_end|>", on_too_long="error"):
    """Tokenise with the model's own chat template; labels only on the assistant answer + <|im_end|>.

    full   = <|im_start|>system ...<|im_end|>\n<|im_start|>user ...<|im_end|>\n<|im_start|>assistant\n ANSWER<|im_end|>\n
    prompt = everything up to and including "<|im_start|>assistant\n" (add_generation_prompt=True)
    The trailing "\n" after <|im_end|> is dropped: the model must learn to emit <|im_end|> and stop.
    """
    prompt = _ids(tok.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True))
    full = _ids(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=False))
    if full[:len(prompt)] != prompt:
        raise ValueError("prompt tokens are not a prefix of the full conversation tokens")
    eos_id = tok.convert_tokens_to_ids(eos_token)
    end = len(full) - 1 - full[::-1].index(eos_id)          # last <|im_end|> = end of the answer
    if end < len(prompt):
        raise ValueError("no <|im_end|> after the assistant answer")
    input_ids = full[:end + 1]
    labels = [IGNORE] * len(prompt) + input_ids[len(prompt):]
    if len(input_ids) > max_length:
        if on_too_long == "error":
            raise ValueError(f"example has {len(input_ids)} tokens > max_length {max_length}")
        input_ids, labels = input_ids[:max_length], labels[:max_length]
    return {"input_ids": input_ids, "labels": labels, "attention_mask": [1] * len(input_ids)}


def pad_collate(batch, pad_id):
    """Right-pad; padded labels are -100 so padding never counts in the loss (EOS labels are kept
    even though SmolLM2's pad token is <|im_end|>, because labels are built per example)."""
    import torch
    n = max(len(b["input_ids"]) for b in batch)
    out = {"input_ids": [], "labels": [], "attention_mask": []}
    for b in batch:
        k = n - len(b["input_ids"])
        out["input_ids"].append(b["input_ids"] + [pad_id] * k)
        out["labels"].append(b["labels"] + [IGNORE] * k)
        out["attention_mask"].append(b["attention_mask"] + [0] * k)
    return {key: torch.tensor(v, dtype=torch.long) for key, v in out.items()}


# ---------------------------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------------------------
def stratified_split(pairs, val_fraction, seed):
    """Per-type validation counts by largest remainder, so the total is round(val_fraction * N)
    (894 -> 134) and every type is in both splits. Shuffle within each type with `seed`."""
    by_type = defaultdict(list)
    for p in pairs:
        by_type[p["type"]].append(p)
    types = sorted(by_type)
    total_val = round(val_fraction * len(pairs))
    exact = {t: val_fraction * len(by_type[t]) for t in types}
    n_val = {t: max(1, math.floor(exact[t])) for t in types}
    for t in sorted(types, key=lambda t: (-(exact[t] - math.floor(exact[t])), t)):
        if sum(n_val.values()) >= total_val:
            break
        n_val[t] += 1
    rng = random.Random(seed)
    train, val = [], []
    for t in types:
        items = sorted(by_type[t], key=lambda p: p["id"])
        rng.shuffle(items)
        val += items[:n_val[t]]
        train += items[n_val[t]:]
    return sorted(train, key=lambda p: p["id"]), sorted(val, key=lambda p: p["id"])


# ---------------------------------------------------------------------------------------------
# Leakage checks
# ---------------------------------------------------------------------------------------------
def _norm_q(s):
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", str(s).lower().replace("’", "'"))).strip()


def test_identifiers(tests):
    """fdc ids and Open Food Facts barcodes named in the test questions' source column."""
    ids = set()
    for s in tests["source"]:
        ids |= {f"fdc:{m}" for m in re.findall(r"fdc_id\s*(\d+)", s)}
        ids |= {f"off:{m}" for m in re.findall(r"barcode\s*(\d+)", s)}
    return ids


def pair_identifiers(pair):
    return {x.strip() for x in str(pair.get("source", "")).split(";") if x.strip() and x.strip() != "none"}


def leakage_report(pairs, tests):
    tq = {_norm_q(q): i for q, i in zip(tests["question"], tests["id"])}
    tids = test_identifiers(tests)
    exact = [{"pair_id": p["id"], "test_id": tq[_norm_q(p["question"])]} for p in pairs if _norm_q(p["question"]) in tq]
    ident = [{"pair_id": p["id"], "identifiers": sorted(pair_identifiers(p) & tids)}
             for p in pairs if pair_identifiers(p) & tids]
    # near-duplicates: word Jaccard >= 0.8 between any pair question and any test question
    tw = [(i, set(_norm_q(q).split())) for q, i in zip(tests["question"], tests["id"])]
    near = []
    for p in pairs:
        pw = set(_norm_q(p["question"]).split())
        for i, w in tw:
            j = len(pw & w) / max(1, len(pw | w))
            if j >= 0.8:
                near.append({"pair_id": p["id"], "test_id": i, "jaccard": round(j, 3)})
    return {"n_test_identifiers": len(tids), "test_identifiers": sorted(tids),
            "exact_question_matches": exact, "identifier_overlaps": ident, "near_duplicates_jaccard_0.8": near,
            "clean": not exact and not ident}


# ---------------------------------------------------------------------------------------------
# Few-shot
# ---------------------------------------------------------------------------------------------
def select_fewshot(train, types, seed, tests):
    """First pair (after a seeded shuffle) of each requested type from the TRAIN split, skipping any
    pair that shares an identifier or question with the test set."""
    tids = test_identifiers(tests)
    tq = {_norm_q(q) for q in tests["question"]}
    rng = random.Random(seed)
    out = []
    for t in types:
        cands = [p for p in train if p["type"] == t and not (pair_identifiers(p) & tids) and _norm_q(p["question"]) not in tq]
        cands = sorted(cands, key=lambda p: p["id"])
        rng.shuffle(cands)
        out.append(cands[0])
    return out


def type_counts(pairs):
    return dict(sorted(Counter(p["type"] for p in pairs).items()))
