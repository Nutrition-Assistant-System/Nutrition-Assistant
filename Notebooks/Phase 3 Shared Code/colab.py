"""Colab helpers: keep every Phase 3 result file in Google Drive so a disconnect never loses results.

On Drive the files are kept under their logical names (data/, memory/, training/<run>/, eval/, grading/, analysis/,
deployment/, pipeline_checks/); in the repository each one lives in its model folder (see ROUTES in config.py).
"""
import os, shutil

from .config import load_config, result_folders, rp


def drive_results_dir(cfg=None):
    cfg = cfg or load_config()
    return os.path.join(cfg["training"]["output_root"], "results")


def _newer(s, d):
    return not os.path.exists(d) or os.path.getmtime(s) > os.path.getmtime(d)


def _repo_files():
    """(logical relative path, repository path) of every result file in the repository."""
    out = {}
    for kind, base in result_folders():
        if not os.path.isdir(base):
            continue
        for root, _, files in os.walk(base):
            for f in files:
                p = os.path.join(root, f)
                logical = os.path.join(kind, os.path.relpath(p, base))
                if os.path.abspath(rp(*logical.split(os.sep))) == os.path.abspath(p):   # file really belongs to this kind
                    out[logical] = p
    return out


def sync_from_drive():
    src = drive_results_dir()
    if not os.path.exists(src):
        return
    for root, _, files in os.walk(src):
        for f in files:
            s = os.path.join(root, f)
            d = rp(*os.path.relpath(s, src).split(os.sep))
            if _newer(s, d):
                shutil.copy2(s, d)
    print(f"restored results from {src}")


def sync_to_drive():
    dst = drive_results_dir()
    for logical, p in _repo_files().items():
        d = os.path.join(dst, logical)
        os.makedirs(os.path.dirname(d), exist_ok=True)
        if _newer(p, d):
            shutil.copy2(p, d)
    print(f"results saved to {dst}")


def zip_results():
    """Zip every result file (logical names) into Drive, to upload back to the repository or to the project thread."""
    sync_to_drive()
    out = os.path.join(load_config()["training"]["output_root"], "phase3_results")
    path = shutil.make_archive(out, "zip", os.path.dirname(drive_results_dir()), "results")
    print("zipped:", path)
    return path
