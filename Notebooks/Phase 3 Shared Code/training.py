"""One training loop for LoRA, QLoRA and Unsloth-QLoRA (Stages 3-5).

Everything that must be identical across the three runs lives here: data and loss masks, step count,
optimizer, scheduler, evaluation/checkpoint rules, best-checkpoint selection and the cost measurements.
The callers only differ in how they load the base model and attach the adapter.
"""
import json, math, os, platform, shutil, subprocess, time

from .config import load_config, repo_path, set_seed, rp
from . import data as D


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------
def load_split(cfg, name):
    path = repo_path(f"{cfg['data']['out_dir']}/{name}.jsonl")
    if not os.path.exists(path):
        raise SystemExit(f"{path} missing: run Notebooks/Instruct Model/Code/prepare_data.py first")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class ListDataset:
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def build_datasets(cfg, tok):
    t = cfg["training"]
    enc = lambda rows: ListDataset([D.encode_example(tok, r["messages"], t["max_length"], cfg["model"]["eos_token"],
                                                     t["on_too_long"]) for r in rows])
    return enc(load_split(cfg, "train")), enc(load_split(cfg, "val"))


def planned_steps(cfg, n_train):
    """Optimizer steps for the full run: ceil(ceil(N / batch) / grad_accum) per epoch x epochs.
    760 pairs -> 380 micro-batches -> 48 optimizer steps per epoch (the last one accumulates 4) -> 144.
    The same number is passed as max_steps to every run so LoRA, QLoRA and Unsloth take the same steps."""
    t = cfg["training"]
    per_epoch = math.ceil(math.ceil(n_train / t["per_device_train_batch_size"]) / t["gradient_accumulation_steps"])
    return per_epoch, per_epoch * t["num_train_epochs"]


# ---------------------------------------------------------------------------------------------
# Environment facts
# ---------------------------------------------------------------------------------------------
def versions():
    out = {"python": platform.python_version()}
    for m in ["torch", "transformers", "peft", "accelerate", "bitsandbytes", "trl", "unsloth", "datasets"]:
        try:
            out[m] = __import__(m).__version__
        except Exception:
            out[m] = None
    try:
        import torch
        out["cuda"] = torch.version.cuda
        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        out["gpu_total_memory_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 2) \
            if torch.cuda.is_available() else None
    except Exception:
        pass
    try:
        out["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                                           capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        out["nvidia_smi"] = None
    return out


def dir_size_mb(path):
    total = 0
    for root, _, files in os.walk(path):
        total += sum(os.path.getsize(os.path.join(root, f)) for f in files)
    return round(total / 1024 ** 2, 2)


def lora_config(cfg, target_modules=None):
    from peft import LoraConfig
    lc = cfg["training"]["lora"]
    return LoraConfig(r=lc["r"], lora_alpha=lc["lora_alpha"], lora_dropout=lc["lora_dropout"],
                      target_modules=target_modules or lc["target_modules"], bias=lc["bias"], task_type="CAUSAL_LM")


# ---------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------
def train(cfg, model, tok, run_name, method, smoke=False, resume=False, output_root=None, extra=None):
    """Train `model` (base + adapter already attached) and save the best adapter and all measurements.

    Returns the metrics dict. Files:
      <output_root>/<run_name>/checkpoint-*/      Trainer checkpoints (Drive: survive disconnects)
      <output_root>/<run_name>/best_adapter/      adapter of the lowest-validation-loss checkpoint
      Notebooks/<model folder>/Results/Training/<run_name>/metrics.json, log_history.json, trainer_state.json
    """
    import torch
    from transformers import Trainer, TrainingArguments, TrainerCallback

    t = cfg["training"]
    seed = cfg["project"]["seed"]
    set_seed(seed)
    if smoke:
        run_name = f"{run_name}_smoke"
    out_root = output_root or t["output_root"]
    run_dir = os.path.join(out_root, run_name)
    res_dir = rp("training", run_name)
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    train_ds, val_ds = build_datasets(cfg, tok)
    per_epoch, total_steps = planned_steps(cfg, len(train_ds))
    max_steps = t["smoke_test_max_steps"] if smoke else total_steps
    eval_steps = max(1, max_steps // 2) if smoke else t["eval_steps"]
    warmup_steps = math.ceil(t["warmup_ratio"] * max_steps)

    class FinalStepEval(TrainerCallback):
        """Also evaluate and save at the last step (144 is not a multiple of 25), so the final
        weights take part in best-checkpoint selection."""
        def on_step_end(self, args, state, control, **kw):
            if state.global_step >= state.max_steps:
                control.should_evaluate = True
                control.should_save = True
            return control

    use_cuda = torch.cuda.is_available()
    args = TrainingArguments(
        output_dir=run_dir, run_name=run_name, seed=seed, data_seed=seed,
        per_device_train_batch_size=t["per_device_train_batch_size"],
        per_device_eval_batch_size=t["per_device_eval_batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        max_steps=max_steps, learning_rate=t["learning_rate"], lr_scheduler_type=t["lr_scheduler_type"],
        warmup_steps=warmup_steps, weight_decay=t["weight_decay"], max_grad_norm=t["max_grad_norm"],
        optim=t["optim"], fp16=bool(t["fp16"] and use_cuda),
        gradient_checkpointing=t["gradient_checkpointing"],
        eval_strategy="steps", eval_steps=eval_steps, save_strategy="steps", save_steps=eval_steps,
        logging_strategy="steps", logging_steps=t["logging_steps"], logging_first_step=True,
        load_best_model_at_end=True, metric_for_best_model=t["select_best_by"], greater_is_better=False,
        save_total_limit=t["save_total_limit"], report_to="none", remove_unused_columns=False,
        dataloader_num_workers=0, use_cpu=not use_cuda,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=lambda b: D.pad_collate(b, tok.pad_token_id), callbacks=[FinalStepEval()])

    # trainable parameters (the brief's model.print_trainable_parameters())
    model.print_trainable_parameters()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())

    has_ckpt = any(d.startswith("checkpoint-") for d in os.listdir(run_dir))
    if use_cuda:
        torch.cuda.synchronize()
        mem_before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()                      # peak belongs to this run only
    t0 = time.perf_counter()
    trainer.train(resume_from_checkpoint=True if (resume and has_ckpt) else None)
    if use_cuda:
        torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    peak_alloc = torch.cuda.max_memory_allocated() if use_cuda else None
    peak_reserved = torch.cuda.max_memory_reserved() if use_cuda else None

    best_dir = os.path.join(run_dir, "best_adapter")
    if os.path.exists(best_dir):
        shutil.rmtree(best_dir)
    trainer.model.save_pretrained(best_dir)                     # best checkpoint is loaded at the end
    adapter_mb, adapter_files = dir_size_mb(best_dir), sorted(os.listdir(best_dir))   # adapter only
    tok.save_pretrained(best_dir)                               # tokenizer added after measuring
    st = trainer.state
    hist = st.log_history
    evals = [h for h in hist if "eval_loss" in h]
    metrics = {
        "run_name": run_name, "method": method, "smoke_test": smoke,
        "resumed_from_checkpoint": bool(resume and has_ckpt),
        "model_id": cfg["model"]["model_id"], "revision": cfg["model"]["revision"],
        "trainable_params": trainable, "all_params_incl_adapter": all_params,
        "trainable_pct": round(100 * trainable / all_params, 4),
        "n_train": len(train_ds), "n_val": len(val_ds),
        "steps_per_epoch": per_epoch, "planned_steps": max_steps, "actual_steps": st.global_step,
        "epochs_completed": round(st.epoch or 0, 3), "warmup_steps": warmup_steps, "eval_steps": eval_steps,
        "effective_batch_size": t["per_device_train_batch_size"] * t["gradient_accumulation_steps"],
        "learning_rate": t["learning_rate"], "max_length": t["max_length"],
        "best_val_loss": st.best_metric, "best_checkpoint": st.best_model_checkpoint,
        "best_step": int(st.best_model_checkpoint.rsplit("-", 1)[-1]) if st.best_model_checkpoint else None,
        "final_val_loss": evals[-1]["eval_loss"] if evals else None,
        "train_time_s": round(wall, 1), "train_time_min": round(wall / 60, 2),
        "time_includes": "trainer.train() wall clock: forward/backward/optimizer steps plus the in-run validation passes and checkpoint saves",
        "memory_allocated_before_train_gib": round(mem_before / 1024 ** 3, 3) if use_cuda else None,
        "peak_gpu_memory_allocated_gib": round(peak_alloc / 1024 ** 3, 3) if use_cuda else None,
        "peak_gpu_memory_reserved_gib": round(peak_reserved / 1024 ** 3, 3) if use_cuda else None,
        "adapter_size_mb": adapter_mb,
        "adapter_files": adapter_files,
        "adapter_dir": best_dir,
        "versions": versions(),
        **(extra or {}),
    }
    json.dump(metrics, open(os.path.join(res_dir, "metrics.json"), "w"), indent=2)
    json.dump(hist, open(os.path.join(res_dir, "log_history.json"), "w"), indent=2)
    print(json.dumps({k: metrics[k] for k in ["trainable_params", "actual_steps", "best_val_loss", "best_step",
                                              "train_time_min", "peak_gpu_memory_allocated_gib", "adapter_size_mb"]}, indent=2))
    return metrics, trainer
