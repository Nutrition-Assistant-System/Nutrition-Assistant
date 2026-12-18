"""QLoRA with Unsloth (brief Part B): same model, data, adapter, steps and training loop as the
standard QLoRA run; only the model loading/patching comes from Unsloth.

    python Notebooks/Unsloth/Code/train_unsloth.py --smoke
    python Notebooks/Unsloth/Code/train_unsloth.py            [--push] [--resume]

Run it in a FRESH Colab runtime (Unsloth patches transformers at import time, and its dependency pins
can differ from the standard runs). If `import unsloth` fails, this script writes the full error to
Notebooks/Unsloth/Results/Training/unsloth/install_error.log and exits with code 3 so the notebook can record it.

Kept identical to standard QLoRA: model + revision, NF4 4-bit base with fp16 compute, r=16, alpha=32,
dropout=0.05, the 7 linear target modules (= "all-linear" for Llama), 760/134 split, assistant-only
loss, max_length 256, lr 2e-4, linear schedule, warmup 15 steps, effective batch 16, 144 steps, AdamW
(torch), eval every 25 steps + final, best checkpoint by validation loss, seed 42, no gradient
checkpointing. Differences that Unsloth itself introduces are written to metrics.json ("differences").
"""
import argparse, json, os, sys, traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Phase 3 Shared Code"))
from shared.config import load_config, set_seed, rp    # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--output-root", default=None)
    a = ap.parse_args()
    cfg = load_config()
    set_seed(cfg["project"]["seed"])
    err_dir = rp("training", "unsloth")
    os.makedirs(err_dir, exist_ok=True)
    try:
        import unsloth                                   # must be imported before transformers/peft
        from unsloth import FastLanguageModel
    except Exception:
        with open(os.path.join(err_dir, "install_error.log"), "w") as f:
            f.write(traceback.format_exc())
        print(traceback.format_exc())
        print(f"Unsloth import failed: error saved to {err_dir}/install_error.log")
        sys.exit(3)

    import torch
    from shared import training as T
    u, t, lc = cfg["unsloth"], cfg["training"], cfg["training"]["lora"]
    model, tok = FastLanguageModel.from_pretrained(
        model_name=cfg["model"]["model_id"], revision=cfg["model"]["revision"],
        max_seq_length=u["max_seq_length"], load_in_4bit=True, dtype=torch.float16,
        use_exact_model_name=True,          # quantize the same HF checkpoint on the fly, not unsloth's pre-quantized copy
        fix_tokenizer=False,                # keep the exact tokenizer and chat template used by the other runs
        offload_embedding=False,            # embeddings stay on the GPU, as in standard QLoRA
        use_gradient_checkpointing=u["use_gradient_checkpointing"],
        random_state=cfg["project"]["seed"])
    model = FastLanguageModel.get_peft_model(
        model, r=lc["r"], lora_alpha=lc["lora_alpha"], lora_dropout=lc["lora_dropout"], bias=lc["bias"],
        target_modules=u["target_modules"], use_gradient_checkpointing=u["use_gradient_checkpointing"],
        random_state=cfg["project"]["seed"], use_rslora=False, loftq_config=None)
    # Unsloth may return its own tokenizer wrapper: make sure the chat template and pad/eos are unchanged
    assert tok.eos_token == cfg["model"]["eos_token"], f"Unsloth changed eos_token to {tok.eos_token}"
    bnb = getattr(getattr(model, "config", None), "quantization_config", None)
    differences = [
        "Model loaded through unsloth.FastLanguageModel (Unsloth's own NF4 loading and patched Llama kernels: fused "
        "RoPE/RMSNorm/cross-entropy Triton kernels, custom LoRA autograd).",
        f"Unsloth quantization config: {bnb.to_dict() if hasattr(bnb, 'to_dict') else bnb}",
        "use_exact_model_name=True, fix_tokenizer=False, offload_embedding=False so Unsloth loads and quantizes the same "
        "checkpoint, tokenizer and GPU placement as standard QLoRA.",
        "lora_dropout=0.05 kept for comparability; Unsloth's fastest path assumes dropout 0, so this may reduce its speed-up.",
        "Gradient checkpointing off in both runs (Unsloth's default 'unsloth' checkpointing would save memory but costs speed).",
        "Same transformers Trainer loop, data collator, optimizer, scheduler and step count as standard QLoRA (shared/training.py).",
    ]
    m, _ = T.train(cfg, model, tok, "unsloth", "QLoRA with Unsloth", smoke=a.smoke, resume=a.resume,
                   output_root=a.output_root, extra={"base_precision": "nf4 4-bit (Unsloth), fp16 compute",
                                                    "unsloth_version": unsloth.__version__, "differences": differences})
    if a.push and not a.smoke:
        from shared.hub import adapter_card, upload_folder
        repo = cfg["hub"]["unsloth_repo"]
        card = adapter_card(cfg, m, repo.split("/")[-1], "QLoRA adapter trained with Unsloth (Phase 3 Part B comparison run).",
                            load_4bit=True)
        info = upload_folder(cfg, m["adapter_dir"], repo, card, commit_message="unsloth best adapter")
        json.dump(info, open(rp("training", m["run_name"], "hub_upload.json"), "w"), indent=2)
        print("uploaded:", info["url"])


if __name__ == "__main__":
    main()
