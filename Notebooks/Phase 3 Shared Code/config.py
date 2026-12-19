"""Load the Phase 3 configuration and resolve where every Phase 3 file lives.

Phase 3 follows the Phase 2 layout: one folder per model under Notebooks/, each with its notebooks, Code/, Results/
and a numbered figures folder. The code refers to result files by a short logical name, for example
rp("training", "lora", "metrics.json") or rp("eval", "results_qlora.csv"); ROUTES says in which model folder that
file is kept. Colab copies results to and from Google Drive under the same logical names (shared/colab.py).
"""
import os, random, re
import yaml

SHARED_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # Notebooks/Phase 3 Shared Code
NOTEBOOKS = os.path.dirname(SHARED_ROOT)
REPO = os.path.dirname(NOTEBOOKS)
CONFIG = os.path.join(SHARED_ROOT, "config.yaml")
TEST_RESULTS = os.environ.get("P3_RESULTS")      # tests only: every result file under one temporary folder

# (kind, regex for the first name after the kind, folder under Notebooks/). First match wins.
ROUTES = [
    ("data", r".*", "Instruct Model/Results/Data"),
    ("memory", r".*", "LoRA/Results/Memory Estimation"),
    ("training", r"lora(_smoke)?", "LoRA/Results/Training"),
    ("training", r"qlora(_smoke)?|ablation_.*", "QLoRA/Results/Training"),
    ("training", r"unsloth(_smoke)?", "Unsloth/Results/Training"),
    ("eval", r"(results|metrics)_(zeroshot|threeshot)\..*", "Instruct Model/Results/Evaluation"),
    ("eval", r"(results|metrics)_lora\..*", "LoRA/Results/Evaluation"),
    ("eval", r"(results|metrics)_(qlora|ablation_.*)\..*", "QLoRA/Results/Evaluation"),
    ("eval", r"(results|metrics)_unsloth\..*", "Unsloth/Results/Evaluation"),
    ("eval", r"(results|metrics)_(merged_fp16|gguf_q4)\..*", "Local Deployment/Results/Evaluation"),
    ("eval", r".*", "Phase 3 Evaluation/Results/Evaluation"),
    ("grading", r".*", "Phase 3 Evaluation/Results/Grading"),
    ("analysis", r"(cost_table|loss_curves)\..*", "QLoRA/Results/LoRA vs QLoRA"),
    ("analysis", r"ablation_table\..*", "QLoRA/Results/Ablation"),
    ("analysis", r"unsloth_vs_qlora\..*", "Unsloth/Results/Unsloth vs QLoRA"),
    ("analysis", r".*", "Phase 3 Evaluation/Results/Analysis"),
    ("deployment", r".*", "Local Deployment/Results/Deployment"),
    ("pipeline_checks", r".*", "Phase 3 Evaluation/Results/Pipeline Checks"),
]
FOLDERS = {"shared": "Phase 3 Shared Code", "instruct": "Instruct Model", "lora": "LoRA", "qlora": "QLoRA",
           "unsloth": "Unsloth", "deployment": "Local Deployment", "evaluation": "Phase 3 Evaluation"}


def folder(key, *parts):
    """Path inside one of the Phase 3 model folders, e.g. folder("lora", "Code", "train_lora.py")."""
    return os.path.join(NOTEBOOKS, FOLDERS[key], *parts)


def rp(kind, *parts):
    """Physical path of a result file given its logical name (kind, name, ...). Creates the parent folder."""
    if TEST_RESULTS:
        p = os.path.join(TEST_RESULTS, kind, *parts)
    else:
        name = parts[0] if parts else ""
        base = next((b for k, rx, b in ROUTES if k == kind and re.fullmatch(rx, name)), None)
        if base is None:
            raise KeyError(f"no folder for result {kind}/{'/'.join(parts)}")
        p = os.path.join(NOTEBOOKS, base, *parts)
    os.makedirs(os.path.dirname(p) if parts and "." in parts[-1] else p, exist_ok=True)
    return p


def result_folders():
    """(kind, physical folder) pairs, for walking every result file (Colab Drive sync)."""
    if TEST_RESULTS:
        return [(k, os.path.join(TEST_RESULTS, k)) for k in sorted({k for k, _, _ in ROUTES})]
    seen = []
    for k, _, b in ROUTES:
        if (k, b) not in seen:
            seen.append((k, b))
    return [(k, os.path.join(NOTEBOOKS, b)) for k, b in seen]


def load_config(path=None):
    with open(path or CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["system_prompt"] = " ".join(cfg["system_prompt"].split())   # folded YAML -> one clean line
    return cfg


def repo_path(rel):
    return rel if os.path.isabs(rel) else os.path.join(REPO, rel)


def set_seed(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def hf_token(cfg):
    """HF token from Colab Secrets or the environment; never printed or saved."""
    name = cfg["credentials"]["huggingface_secret_name"]
    try:
        from google.colab import userdata  # type: ignore
        tok = userdata.get(name)
        if tok:
            return tok
    except Exception:
        pass
    return os.environ.get(name)
