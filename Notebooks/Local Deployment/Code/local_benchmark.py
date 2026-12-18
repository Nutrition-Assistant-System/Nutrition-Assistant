"""Step 11, on the laptop: register the GGUF model in Ollama, score all 30 test questions through Ollama's
OpenAI-compatible API, measure the generation speed and record the laptop's specifications.

    pip install pandas pyyaml
    python "Notebooks/Local Deployment/Code/local_benchmark.py" --gguf-dir <folder with the .gguf and Modelfile>

Needs only Python 3.9+, pandas and pyyaml, and Ollama running (the desktop app, or `ollama serve`).
Writes (all under the Results folders of the Phase 3 model folders/):
    eval/results_gguf_q4.csv, eval/metrics_gguf_q4.json      the 30 scored answers (same rules as every model)
    deployment/laptop_speed.csv                              per-question tokens and tokens/s (Ollama timings)
    deployment/laptop_benchmark.json                         laptop specs, GGUF size, speed summary, accuracy
"""
import argparse, json, os, platform, re, shutil, statistics, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "Phase 3 Shared Code"))
from shared.config import load_config, rp, folder            # noqa: E402
from shared.data import load_tests, prompt_messages       # noqa: E402


def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60, shell=isinstance(cmd, str)).stdout.strip()
    except Exception as e:
        return f"unavailable ({type(e).__name__})"


def laptop_specs():
    s = {"os": f"{platform.system()} {platform.release()}", "os_version": platform.version(), "machine": platform.machine(),
         "python": platform.python_version()}
    sysname = platform.system()
    if sysname == "Darwin":
        s["cpu"] = run(["sysctl", "-n", "machdep.cpu.brand_string"])
        s["cpu_cores"] = run(["sysctl", "-n", "hw.ncpu"])
        mem = run(["sysctl", "-n", "hw.memsize"])
        s["ram_gb"] = round(int(mem) / 1e9, 1) if mem.isdigit() else mem
        gpu = run(["system_profiler", "SPDisplaysDataType"])
        s["gpu"] = "; ".join(sorted(set(l.split(":", 1)[1].strip() for l in gpu.splitlines() if "Chipset Model" in l))) or gpu[:200]
        s["model"] = run(["sysctl", "-n", "hw.model"])
    elif sysname == "Windows":
        ps = lambda q: run(["powershell", "-NoProfile", "-Command", q])
        s["cpu"] = ps("(Get-CimInstance Win32_Processor).Name")
        s["cpu_cores"] = ps("(Get-CimInstance Win32_Processor).NumberOfLogicalProcessors")
        mem = ps("(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory")
        s["ram_gb"] = round(int(mem) / 1e9, 1) if mem.isdigit() else mem
        s["gpu"] = ps("(Get-CimInstance Win32_VideoController).Name -join '; '")
        s["model"] = ps("(Get-CimInstance Win32_ComputerSystem).Model")
    else:
        cpu = run("grep -m1 'model name' /proc/cpuinfo")
        s["cpu"] = cpu.split(":", 1)[1].strip() if ":" in cpu else cpu
        s["cpu_cores"] = os.cpu_count()
        mem = run("grep MemTotal /proc/meminfo")
        m = re.search(r"(\d+)", mem)
        s["ram_gb"] = round(int(m.group(1)) * 1024 / 1e9, 1) if m else mem
        s["gpu"] = run("lspci 2>/dev/null | grep -iE 'vga|3d|display'") or "none found"
        s["model"] = run("cat /sys/devices/virtual/dmi/id/product_name 2>/dev/null")
    if shutil.which("nvidia-smi"):
        s["nvidia_gpu"] = run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    s["ollama_version"] = run(["ollama", "--version"])
    return s


def api(base, path, payload=None, timeout=900):
    req = urllib.request.Request(base + path, data=None if payload is None else json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main():
    cfg = load_config()
    d = cfg["deployment"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf-dir", default=HERE, help="folder with the .gguf file and the Modelfile")
    ap.add_argument("--model", default=d["ollama_model_name"])
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--skip-create", action="store_true")
    ap.add_argument("--laptop-name", default="", help="e.g. 'Majd's MacBook Air' (saved in the results)")
    a = ap.parse_args()
    out = rp("deployment")
    os.makedirs(out, exist_ok=True)

    try:
        api(a.host, "/api/version")
    except Exception as e:
        raise SystemExit(f"Ollama is not reachable at {a.host} ({e}). Start the Ollama app or run `ollama serve`.")

    gguf = os.path.join(a.gguf_dir, d["gguf_q4_name"])
    modelfile = os.path.join(a.gguf_dir, "Modelfile")
    if not os.path.exists(gguf):
        raise SystemExit(f"{gguf} not found. Download it first (see Notebooks/Local Deployment/README.md).")
    if not a.skip_create:
        if not os.path.exists(modelfile):
            shutil.copy(os.path.join(HERE, "Modelfile"), modelfile)
        print(f"$ ollama create {a.model} -f Modelfile   (in {a.gguf_dir})")
        subprocess.run(["ollama", "create", a.model, "-f", "Modelfile"], cwd=a.gguf_dir, check=True)

    specs = laptop_specs()
    print(json.dumps(specs, indent=2))

    # 1) accuracy: the shared score.py through the OpenAI-compatible endpoint (temperature 0, 96 tokens)
    score = folder("evaluation", "Code", "score.py")
    subprocess.run([sys.executable, score, "--key", "gguf_q4", "--backend", "openai", "--base-url", a.host + "/v1",
                    "--api-model", a.model, "--note", a.laptop_name or specs.get("cpu", "")], check=True)
    metrics = json.load(open(rp("eval", "metrics_gguf_q4.json")))

    # 2) speed: Ollama's own timings (eval_count / eval_duration = generated tokens per second)
    tests = load_tests(cfg)
    rows = []
    api(a.host, "/api/chat", {"model": a.model, "messages": prompt_messages("How much protein is in 100 g of rice?", cfg["system_prompt"]),
                              "stream": False, "options": {"temperature": 0, "num_predict": cfg["generation"]["max_new_tokens"]}})
    for r in tests.to_dict("records"):
        t0 = time.perf_counter()
        res = api(a.host, "/api/chat", {"model": a.model, "messages": prompt_messages(r["question"], cfg["system_prompt"]),
                                        "stream": False, "options": {"temperature": 0, "num_predict": cfg["generation"]["max_new_tokens"],
                                                                     "seed": cfg["generation"]["seed"]}})
        wall = time.perf_counter() - t0
        ev, evd = res.get("eval_count", 0), res.get("eval_duration", 0) / 1e9
        pe, ped = res.get("prompt_eval_count", 0), res.get("prompt_eval_duration", 0) / 1e9
        rows.append({"id": r["id"], "generated_tokens": ev, "gen_seconds": round(evd, 4),
                     "gen_tokens_per_s": round(ev / evd, 2) if evd else None,
                     "prompt_tokens": pe, "prompt_tokens_per_s": round(pe / ped, 1) if ped else None,
                     "wall_s": round(wall, 3), "done_reason": res.get("done_reason")})
        print(f"  Q{r['id']:>2}: {rows[-1]['gen_tokens_per_s']} tok/s ({ev} tokens)")
    import pandas as pd
    sp = pd.DataFrame(rows)
    sp.to_csv(os.path.join(out, "laptop_speed.csv"), index=False)
    try:
        ps = api(a.host, "/api/ps")
        loaded = [{"name": m.get("name"), "size_bytes": m.get("size"), "size_vram_bytes": m.get("size_vram")} for m in ps.get("models", [])]
    except Exception:
        loaded = []
    tot_tok, tot_s = int(sp.generated_tokens.sum()), float(sp.gen_seconds.sum())
    bench = {
        "laptop_name": a.laptop_name, "specs": specs, "ollama_model": a.model,
        "gguf_file": os.path.basename(gguf), "gguf_bytes": os.path.getsize(gguf),
        "gguf_mb": round(os.path.getsize(gguf) / 1e6, 1), "gguf_gib": round(os.path.getsize(gguf) / 1024 ** 3, 3),
        "speed": {"tokens_per_s_overall": round(tot_tok / tot_s, 2) if tot_s else None,
                  "tokens_per_s_median_per_question": round(statistics.median([x for x in sp.gen_tokens_per_s if x]), 2),
                  "prompt_tokens_per_s_median": round(statistics.median([x for x in sp.prompt_tokens_per_s if x]), 1),
                  "mean_wall_s_per_answer": round(float(sp.wall_s.mean()), 3),
                  "method": "Ollama /api/chat eval_count / eval_duration (generation only), 30 test questions, after one warm-up"},
        "loaded_models": loaded,
        "ollama_ps": run(["ollama", "ps"]),   # PROCESSOR column = Ollama's own CPU/GPU split (check against specs.gpu)
        "accuracy": metrics.get("accuracy"), "accuracy_provisional_auto_only": metrics.get("accuracy_provisional_auto_only"),
        "refusal_accuracy": metrics.get("refusal_accuracy"), "key_values_correct": metrics.get("key_values_correct"),
        "answers_stopped_at_stop_token": metrics.get("answers_stopped_at_stop_token"),
        "status": metrics.get("status"),
        "date": time.strftime("%Y-%m-%d %H:%M"),
    }
    json.dump(bench, open(os.path.join(out, "laptop_benchmark.json"), "w"), indent=2)
    print(json.dumps({k: bench[k] for k in ["gguf_mb", "speed", "ollama_ps", "accuracy_provisional_auto_only", "refusal_accuracy"]}, indent=2))
    print("\nDone. Send back the folder the Results folders of the Phase 3 model folders/ (or commit it).")


if __name__ == "__main__":
    main()
