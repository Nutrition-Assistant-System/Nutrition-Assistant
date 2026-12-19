"""Model cards and uploads to the team's private Hugging Face organization."""
import json, os

from .config import hf_token

CARD = """---
base_model: {model_id}
library_name: {library}
license: apache-2.0
language: [en]
tags: [nutrition, food-labels, {tags}]
---

# {title}

{summary}

Course project DS493 (Building LLM Systems), Phase 3: *LoRA, QLoRA and Local Deployment*.
Repository: https://github.com/Nutrition-Assistant-System/Nutrition-Assistant (Phase 3 folders under `Notebooks/`).

## Training

| Setting | Value |
|---|---|
| Base model | `{model_id}` @ `{revision_short}` |
| Method | {method} |
| Data | 760 training / 134 validation pairs from `Data/SFT/sft_pairs.jsonl` (13 types, stratified 85/15, seed 42); no test question or test food used |
| Format | the model's own ChatML template, one fixed system prompt, loss on assistant answers only |
| LoRA | r=16, alpha=32, dropout=0.05, all linear layers (q,k,v,o,gate,up,down) |
| Optimisation | AdamW, lr 2e-4, linear schedule, warmup 10%, effective batch 16 (2 x 8), {steps} steps (3 epochs), fp16 |
| Checkpoint | lowest validation loss, evaluated every 25 steps |

## Measured cost ({gpu})

{metrics_table}

## Evaluation

{eval_text}

## Use

{usage}

## Limitations

A student research model trained on 894 template-generated pairs. It can give wrong nutrition values and
must not be used for dietary or medical advice. Data: USDA FoodData Central (CC0) and Open Food Facts (ODbL 1.0).
"""


def metrics_table(m):
    rows = [("Trainable parameters", f"{m.get('trainable_params', 0):,} ({m.get('trainable_pct')}%)"),
            ("Peak GPU memory (max_memory_allocated)", f"{m.get('peak_gpu_memory_allocated_gib')} GiB"),
            ("Training time", f"{m.get('train_time_min')} min"),
            ("Adapter size", f"{m.get('adapter_size_mb')} MB"),
            ("Best validation loss", f"{m.get('best_val_loss')} (step {m.get('best_step')})")]
    return "| Measure | Value |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in rows)


def adapter_card(cfg, m, title, summary, eval_metrics=None, load_4bit=False):
    eval_text = "Not scored yet." if not eval_metrics else (
        f"30 test questions, greedy decoding, 96 new tokens: accuracy "
        f"{eval_metrics.get('accuracy') if eval_metrics.get('accuracy') is not None else 'pending hand grades'}"
        f"{'%' if eval_metrics.get('accuracy') is not None else ''}; auto-scored part "
        f"{eval_metrics.get('accuracy_provisional_auto_only')}% of 22; refusal accuracy {eval_metrics.get('refusal_accuracy')}%.")
    usage = ("```python\nfrom transformers import AutoModelForCausalLM, AutoTokenizer\nfrom peft import PeftModel\n"
             f"base = AutoModelForCausalLM.from_pretrained('{cfg['model']['model_id']}', revision='{cfg['model']['revision']}', dtype='float16')\n"
             f"model = PeftModel.from_pretrained(base, '{{repo}}')\ntok = AutoTokenizer.from_pretrained('{{repo}}')\n"
             f"msgs = [{{'role': 'system', 'content': SYSTEM_PROMPT}}, {{'role': 'user', 'content': 'How much protein is in 100 g of tofu?'}}]\n"
             "ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors='pt')\n"
             "print(tok.decode(model.generate(ids, max_new_tokens=96, do_sample=False)[0][ids.shape[1]:]))\n```\n\n"
             f"SYSTEM_PROMPT (used in training and evaluation):\n\n> {cfg['system_prompt']}")
    return CARD.format(model_id=cfg["model"]["model_id"], revision_short=cfg["model"]["revision"][:10], library="peft",
                       tags="lora" + (", qlora" if load_4bit else ""), title=title, summary=summary, method=m.get("method"),
                       steps=m.get("actual_steps"), gpu=(m.get("versions") or {}).get("gpu"), metrics_table=metrics_table(m),
                       eval_text=eval_text, usage=usage)


def upload_folder(cfg, folder, repo_id, card_text=None, allow_patterns=None, commit_message="upload"):
    from huggingface_hub import HfApi
    token = hf_token(cfg)
    if not token:
        raise SystemExit("No HF token: add HF_TOKEN to Colab Secrets (key icon) with write access to the org.")
    if card_text:
        with open(os.path.join(folder, "README.md"), "w", encoding="utf-8") as f:
            f.write(card_text.replace("{repo}", repo_id))
    api = HfApi(token=token)
    api.create_repo(repo_id, private=cfg["hub"]["private"], exist_ok=True)
    api.upload_folder(folder_path=folder, repo_id=repo_id, allow_patterns=allow_patterns, commit_message=commit_message)
    info = api.model_info(repo_id)
    return {"repo_id": repo_id, "url": f"https://huggingface.co/{repo_id}", "private": info.private, "sha": info.sha,
            "files": sorted(s.rfilename for s in info.siblings)}
