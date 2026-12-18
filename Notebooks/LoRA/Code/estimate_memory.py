"""Step 06: theoretical GPU memory for the LoRA and QLoRA runs, written down BEFORE training.

    python Notebooks/LoRA/Code/estimate_memory.py

Uses the real model config (config.json of the pinned revision) and the real LoRA settings. The
trainable-parameter count is computed twice: analytically from the architecture, and by building the
model on PyTorch's `meta` device and attaching the PEFT adapter (no weights are downloaded or allocated).
Method (Chapter 2, memory per parameter): total = frozen base weights + trainable weights + gradients
+ optimizer states + activations. Bytes per element:
    fp16 base weight 2 | NF4 base weight 0.5 (+ one fp32 absmax per 64-weight block = 4/64)
    LoRA adapter (fp32 master copy, PEFT upcasts adapters when the base is fp16) 4
    gradient (fp32, same dtype as the trainable weight) 4 | AdamW states m and v (fp32) 8
Activations are an ESTIMATE (Korthikanti et al. 2022, per transformer layer s*b*h*(34 + 5*a*s/h) bytes
in 16-bit, plus the inputs each LoRA module keeps for its backward pass, plus the logits for the loss).
These are theoretical numbers; the measured peaks come from torch.cuda.max_memory_allocated() in Stages 3-5.
Outputs: Notebooks/LoRA/Results/Memory Estimation/memory_estimate.json and memory_estimate.md
"""
import json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Phase 3 Shared Code"))
from shared.config import load_config, repo_path, rp   # noqa: E402

GB = 1024 ** 3   # GiB (binary), same unit as the measured peaks


def lora_params_analytic(c, r):
    h, i, L = c["hidden_size"], c["intermediate_size"], c["num_hidden_layers"]
    hd = h // c["num_attention_heads"]
    kv = c["num_key_value_heads"] * hd
    linears = {"q_proj": (h, h), "k_proj": (h, kv), "v_proj": (h, kv), "o_proj": (h, h),
               "gate_proj": (h, i), "up_proj": (h, i), "down_proj": (i, h)}
    per_layer = sum(r * (a + b) for a, b in linears.values())
    return per_layer * L, linears


def base_params_analytic(c):
    h, i, L, V = c["hidden_size"], c["intermediate_size"], c["num_hidden_layers"], c["vocab_size"]
    hd = h // c["num_attention_heads"]
    kv = c["num_key_value_heads"] * hd
    linear = L * (h * h + 2 * h * kv + h * h + 3 * h * i)
    norms = L * 2 * h + h
    embed = V * h
    lm_head = 0 if c.get("tie_word_embeddings") else V * h
    return {"linear_in_layers": linear, "norms": norms, "embedding": embed, "lm_head_untied": lm_head,
            "total": linear + norms + embed + lm_head}


def meta_count(cfg):
    """Build the real architecture on the meta device and count with PEFT (exact, no download of weights)."""
    try:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM
        from peft import LoraConfig, get_peft_model
    except ImportError as e:
        return {"error": f"torch/peft not installed: {e}"}
    mc = AutoConfig.from_pretrained(cfg["model"]["model_id"], revision=cfg["model"]["revision"])
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(mc)
    total = sum(p.numel() for p in model.parameters())
    lc = cfg["training"]["lora"]
    pm = get_peft_model(model, LoraConfig(r=lc["r"], lora_alpha=lc["lora_alpha"], lora_dropout=lc["lora_dropout"],
                                          target_modules=lc["target_modules"], bias=lc["bias"], task_type="CAUSAL_LM"))
    trainable = sum(p.numel() for p in pm.parameters() if p.requires_grad)
    targeted = sorted({n.split(".")[-1] for n, m in pm.named_modules() if hasattr(m, "lora_A")})
    return {"base_params": total, "trainable_params": trainable, "targeted_modules": targeted,
            "trainable_pct": round(100 * trainable / (total + trainable), 4)}


def main():
    cfg = load_config()
    from transformers import AutoConfig
    c = AutoConfig.from_pretrained(cfg["model"]["model_id"], revision=cfg["model"]["revision"]).to_dict()
    t = cfg["training"]
    r = t["lora"]["r"]
    b = t["per_device_train_batch_size"]
    s0 = json.load(open(rp("data", "stage0_verification.json")))
    s_max, s_cfg = s0["max_total_tokens"], t["max_length"]

    base = base_params_analytic(c)
    n_lora, linears = lora_params_analytic(c, r)
    meta = meta_count(cfg)

    h, a, L, V, i = c["hidden_size"], c["num_attention_heads"], c["num_hidden_layers"], c["vocab_size"], c["intermediate_size"]

    def activations(s):
        layer = s * b * h * (34 + 5 * a * s / h)                       # bytes, 16-bit activations
        lora_inputs = s * b * sum(din for din, _ in linears.values()) * 4 * 1.25   # fp32 input copy + dropout mask
        lora_mid = s * b * r * len(linears) * 4                          # A output kept for B's gradient
        logits = s * b * V * (2 + 4 + 4)                                  # fp16 logits, fp32 upcast, fp32 grad
        return {"transformer_layers": layer * L, "lora_saved_inputs": (lora_inputs + lora_mid) * L, "logits_and_loss": logits}

    def total(weights_bytes, s):
        act = activations(s)
        parts = {
            "base_weights": weights_bytes,
            "lora_weights_fp32": n_lora * 4,
            "gradients_fp32": n_lora * 4,
            "adamw_states_fp32": n_lora * 8,
            **{f"activations_{k}": v for k, v in act.items()},
        }
        parts_gb = {k: round(v / GB, 3) for k, v in parts.items()}
        parts_gb["total"] = round(sum(parts.values()) / GB, 2)
        return parts_gb

    fp16_weights = base["total"] * 2
    nf4_weights = base["linear_in_layers"] * (0.5 + 4 / 64) + (base["embedding"] + base["lm_head_untied"] + base["norms"]) * 2
    res = {
        "model_id": cfg["model"]["model_id"], "revision": cfg["model"]["revision"],
        "architecture": {k: c[k] for k in ["hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                                            "num_key_value_heads", "vocab_size", "tie_word_embeddings"]},
        "base_params": base,
        "lora": {"r": r, "target_modules": t["lora"]["target_modules"], "trainable_params_analytic": n_lora,
                 "per_module": {k: r * (x + y) for k, (x, y) in linears.items()},
                 "trainable_pct_of_base": round(100 * n_lora / base["total"], 3)},
        "meta_device_check": meta,
        "batch": {"per_device": b, "grad_accum": t["gradient_accumulation_steps"],
                  "seq_len_upper_bound": s_cfg, "seq_len_longest_example": s_max},
        "weights_gib": {"fp16": round(fp16_weights / GB, 3), "nf4": round(nf4_weights / GB, 3)},
        "estimate_gib": {
            "LoRA (fp16 base), seq 256": total(fp16_weights, s_cfg),
            "LoRA (fp16 base), seq 197": total(fp16_weights, s_max),
            "QLoRA (NF4 base), seq 256": total(nf4_weights, s_cfg),
            "QLoRA (NF4 base), seq 197": total(nf4_weights, s_max),
        },
        "notes": [
            "Theoretical estimate written before training; compare with measured torch.cuda.max_memory_allocated().",
            "Batches are padded to the longest example in the batch, so 197 tokens is the realistic worst case; 256 is the configured cap.",
            "max_memory_allocated() excludes the CUDA context (~0.3-0.5 GB) and allocator fragmentation; nvidia-smi shows more.",
            "QLoRA keeps the tied embedding/lm_head and RMSNorm weights in fp16 (bitsandbytes quantizes nn.Linear layers only).",
            "QLoRA also dequantizes one weight matrix at a time during forward/backward (a few tens of MB, not counted).",
            "Unsloth uses the same parameter, gradient and optimizer memory as QLoRA; its kernels change activation memory.",
        ],
    }
    if "trainable_params" in meta:
        res["lora"]["analytic_matches_meta_peft"] = meta["trainable_params"] == n_lora
    out = rp("memory")
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(f"{out}/memory_estimate.json", "w"), indent=2)

    keys = list(res["estimate_gib"]["LoRA (fp16 base), seq 256"].keys())
    md = ["# Step 06: theoretical memory estimate (before training)", "",
          f"Model `{res['model_id']}` @ `{res['revision'][:10]}`: {base['total']:,} parameters "
          f"({c['num_hidden_layers']} layers, hidden {h}, MLP {i}, {a} heads, {c['num_key_value_heads']} KV heads, vocab {V}, tied embeddings).",
          f"LoRA r={r} on all linear layers (q,k,v,o,gate,up,down): **{n_lora:,} trainable parameters** "
          f"({res['lora']['trainable_pct_of_base']}% of the base)"
          + (f"; the PEFT count on the meta device gives {meta['trainable_params']:,}." if "trainable_params" in meta else "."), "",
          "| Component (GiB) | " + " | ".join(res["estimate_gib"].keys()) + " |",
          "|---|" + "---:|" * len(res["estimate_gib"])]
    for k in keys:
        md.append(f"| {k} | " + " | ".join(str(v[k]) for v in res["estimate_gib"].values()) + " |")
    md += ["", "Bytes per element: fp16 weight 2, NF4 weight 0.5 + 4/64 (absmax), LoRA weight/gradient fp32 4 each, AdamW 8.", ""]
    md += [f"- {n}" for n in res["notes"]]
    open(f"{out}/memory_estimate.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
