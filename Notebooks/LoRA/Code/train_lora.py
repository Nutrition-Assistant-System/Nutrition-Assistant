"""LoRA (16-bit base) and QLoRA (4-bit NF4 base) training, one script, one flag.

    python Notebooks/LoRA/Code/train_lora.py --smoke              # LoRA smoke test (20 steps)
    python Notebooks/LoRA/Code/train_lora.py                      # LoRA full run (144 steps)
    python Notebooks/LoRA/Code/train_lora.py --load-4bit --smoke  # QLoRA smoke test
    python Notebooks/LoRA/Code/train_lora.py --load-4bit          # QLoRA full run
    ... --push      upload the best adapter + model card to the team's private HF org
    ... --resume    continue from the last checkpoint in the run folder (after a Colab disconnect)

--load-4bit is the ONLY difference between the two runs: same model and revision, split, seed,
adapter, optimizer, scheduler, steps, loss mask, evaluation and checkpoint rules (shared/training.py).
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Phase 3 Shared Code"))
from shared.config import load_config, set_seed, rp     # noqa: E402
from shared import training as T                             # noqa: E402


def load_base(cfg, load_4bit, model_path=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    mid = model_path or cfg["model"]["model_id"]
    rev = None if model_path else cfg["model"]["revision"]
    tok = AutoTokenizer.from_pretrained(mid, revision=rev)
    cuda = torch.cuda.is_available()
    dtype = getattr(torch, cfg["training"]["base_dtype"]) if cuda else torch.float32
    kw = {"dtype": dtype}
    if load_4bit:
        from transformers import BitsAndBytesConfig
        q = cfg["training"]["qlora"]
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type=q["bnb_4bit_quant_type"],
            bnb_4bit_compute_dtype=getattr(torch, q["bnb_4bit_compute_dtype"]),
            bnb_4bit_use_double_quant=q["bnb_4bit_use_double_quant"])
        kw["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, **kw)
    if not load_4bit and cuda:
        model.to("cuda")
    model.config.use_cache = False
    if cfg["training"]["gradient_checkpointing"]:
        model.enable_input_require_grads()
    return model, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load-4bit", action="store_true", help="QLoRA: load the frozen base model in 4-bit NF4")
    ap.add_argument("--smoke", action="store_true", help="short smoke test (training.smoke_test_max_steps)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--push", action="store_true", help="upload best adapter + model card to the HF org")
    ap.add_argument("--output-root", default=None, help="override training.output_root (default: Google Drive)")
    ap.add_argument("--model-path", default=None, help="testing only: a local model instead of the configured one")
    ap.add_argument("--config", default=None)
    # ablation only (Step 08b): override one setting; every other setting stays as in config.yaml
    ap.add_argument("--run-name", default=None, help="ablation: name of the run folder (default lora / qlora)")
    ap.add_argument("--lora-r", type=int, default=None, help="ablation: LoRA rank (alpha is set to 2*r, same scale as r=16/alpha=32)")
    ap.add_argument("--learning-rate", type=float, default=None, help="ablation: learning rate")
    ap.add_argument("--epochs", type=int, default=None, help="ablation: number of epochs")
    a = ap.parse_args()

    cfg = load_config(a.config)
    t = cfg["training"]
    if a.lora_r is not None:
        t["lora"]["r"], t["lora"]["lora_alpha"] = a.lora_r, 2 * a.lora_r
    if a.learning_rate is not None:
        t["learning_rate"] = a.learning_rate
    if a.epochs is not None:
        t["num_train_epochs"] = a.epochs
    set_seed(cfg["project"]["seed"])
    from peft import get_peft_model
    model, tok = load_base(cfg, a.load_4bit, a.model_path)
    model = get_peft_model(model, T.lora_config(cfg))
    name, method = ("qlora", "QLoRA (4-bit NF4 base)") if a.load_4bit else ("lora", "LoRA (16-bit fp16 base)")
    name = a.run_name or name
    extra = {"base_precision": "nf4 4-bit, fp16 compute" if a.load_4bit else "fp16",
             "prepare_model_for_kbit_training": False,
             "lora_r": t["lora"]["r"], "lora_alpha": t["lora"]["lora_alpha"], "epochs": t["num_train_epochs"],
             "note": "prepare_model_for_kbit_training is not called, so QLoRA keeps the same fp16 non-linear weights, "
                     "no gradient checkpointing and the same optimizer as LoRA; only the base precision differs."}
    m, _ = T.train(cfg, model, tok, name, method, smoke=a.smoke, resume=a.resume, output_root=a.output_root, extra=extra)

    if a.push and not a.smoke and not a.run_name:
        from shared.hub import adapter_card, upload_folder
        repo = cfg["hub"]["qlora_repo" if a.load_4bit else "lora_repo"]
        summary = (f"{'QLoRA' if a.load_4bit else 'LoRA'} adapter for `{cfg['model']['model_id']}` that answers nutrition "
                   "and food-label questions from USDA FoodData Central and Open Food Facts data, and declines medical "
                   "advice and unknown foods." + (" Trained on the base model loaded in 4-bit NF4." if a.load_4bit else
                                                  " Trained on the base model in fp16."))
        card = adapter_card(cfg, m, repo.split("/")[-1], summary, load_4bit=a.load_4bit)
        info = upload_folder(cfg, m["adapter_dir"], repo, card, commit_message=f"{name} best adapter (step {m['best_step']})")
        json.dump(info, open(rp("training", m["run_name"], "hub_upload.json"), "w"), indent=2)
        print("uploaded:", info["url"], "private =", info["private"])


if __name__ == "__main__":
    main()
