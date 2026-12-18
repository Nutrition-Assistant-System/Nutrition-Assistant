"""Step 11: merge the selected adapter into the fp16 base, check the merge, convert to GGUF (F16 -> Q4_K_M),
verify the file, write the Ollama Modelfile and (optionally) upload to the team's private HF org.

    python "Notebooks/Local Deployment/Code/merge_and_convert.py" --adapter <drive>/lora/best_adapter --out <drive>/deploy
    python "Notebooks/Local Deployment/Code/merge_and_convert.py" --adapter ... --out ... --push
    (--skip-merge / --skip-gguf to redo one part; --adapter defaults to the model chosen in
     the Results/Evaluation folders of each model folder/deployment_choice.json)

The brief: merge into the 16-bit base model, even for a QLoRA adapter; check that the merged model gives the
same answers as the adapter on a few test questions; convert with llama.cpp (convert_hf_to_gguf.py, then
llama-quantize Q4_K_M).
Outputs: <out>/merged/ (weights, not in git), <out>/*.gguf (not in git), <out>/Modelfile,
Notebooks/Local Deployment/Results/Deployment/adapter_vs_merged.json, gguf_info.json, hub_upload_gguf.json, Modelfile (in Notebooks/Local Deployment)
"""
import argparse, hashlib, json, os, shutil, subprocess, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Phase 3 Shared Code"))
from shared.config import load_config, set_seed, rp, folder     # noqa: E402
from shared.data import prompt_messages, load_tests                   # noqa: E402
from shared.modelfile import modelfile_text                           # noqa: E402

DEP = rp("deployment")


def sh(cmd, **kw):
    print("$", " ".join(cmd) if isinstance(cmd, list) else cmd, flush=True)
    subprocess.run(cmd, check=True, **kw)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def greedy(model, tok, cfg, question):
    import torch
    msgs = prompt_messages(question, cfg["system_prompt"])
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
    eos = tok.convert_tokens_to_ids(cfg["model"]["eos_token"])
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=cfg["generation"]["max_new_tokens"], do_sample=False,
                             eos_token_id=[eos], pad_token_id=eos)
    new = out[0, enc["input_ids"].shape[1]:].tolist()
    return new, tok.decode(new, skip_special_tokens=True).strip()


def merge(cfg, adapter, out):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    cuda = torch.cuda.is_available()
    dtype = torch.float16 if cuda else torch.float32
    base = AutoModelForCausalLM.from_pretrained(cfg["model"]["model_id"], revision=cfg["model"]["revision"], dtype=dtype)
    base.to("cuda" if cuda else "cpu")
    tok = AutoTokenizer.from_pretrained(cfg["model"]["model_id"], revision=cfg["model"]["revision"])
    model = PeftModel.from_pretrained(base, adapter)
    model.eval()
    tests = load_tests(cfg).set_index("id")
    qs = [str(q) for q in cfg["deployment"]["compare_questions"]]
    before = {q: greedy(model, tok, cfg, tests.loc[q, "question"]) for q in qs}
    merged = model.merge_and_unload()
    merged.eval()
    after = {q: greedy(merged, tok, cfg, tests.loc[q, "question"]) for q in qs}
    rows = []
    for q in qs:
        same_ids = before[q][0] == after[q][0]
        first_diff = next((i for i, (x, y) in enumerate(zip(before[q][0], after[q][0])) if x != y), None)
        rows.append({"id": q, "question": tests.loc[q, "question"], "adapter_answer": before[q][1],
                     "merged_answer": after[q][1], "identical_tokens": same_ids, "identical_text": before[q][1] == after[q][1],
                     "first_differing_token": first_diff})
    report = {"adapter": adapter, "base_dtype": str(dtype), "device": "cuda" if cuda else "cpu",
              "n_compared": len(rows), "n_identical_text": sum(r["identical_text"] for r in rows),
              "note": "Both models run in the same precision (fp16 base); the adapter model computes W x + B A x, the merged one "
                      "(W + B A) x, so tiny rounding differences can change a greedy token. Differences are recorded, not hidden.",
              "rows": rows}
    os.makedirs(DEP, exist_ok=True)
    json.dump(report, open(os.path.join(DEP, "adapter_vs_merged.json"), "w"), indent=2, ensure_ascii=False)
    print(f"adapter vs merged: {report['n_identical_text']}/{len(rows)} identical answers")
    mdir = os.path.join(out, "merged")
    merged = merged.to(torch.float16)
    merged.save_pretrained(mdir, safe_serialization=True)
    tok.save_pretrained(mdir)
    return mdir


def ensure_llama_cpp(path):
    if not os.path.exists(os.path.join(path, "convert_hf_to_gguf.py")):
        sh(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", path])
    quant = os.path.join(path, "build", "bin", "llama-quantize")
    if not os.path.exists(quant):
        sh(["cmake", "-B", os.path.join(path, "build"), "-S", path, "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF", "-DCMAKE_BUILD_TYPE=Release"])
        sh(["cmake", "--build", os.path.join(path, "build"), "--target", "llama-quantize", "-j", str(os.cpu_count() or 2)])
    sh([sys.executable, "-m", "pip", "install", "-q", "gguf", "sentencepiece", "protobuf"])
    commit = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return quant, commit


def gguf_info(path):
    from gguf import GGUFReader
    r = GGUFReader(path)
    def field(name):
        f = r.fields.get(name)
        if f is None:
            return None
        v = f.parts[f.data[0]]
        try:
            if v.dtype.kind == "u" and v.dtype.itemsize == 1:
                return bytes(v).decode("utf-8")
            x = v.tolist()
            return x[0] if isinstance(x, list) and len(x) == 1 else x
        except Exception:
            return str(v)
    types = {}
    for t in r.tensors:
        types[t.tensor_type.name] = types.get(t.tensor_type.name, 0) + 1
    tmpl = field("tokenizer.chat_template")
    return {"architecture": field("general.architecture"), "n_tensors": len(r.tensors), "tensor_types": types,
            "file_type": field("general.file_type"), "eos_token_id": field("tokenizer.ggml.eos_token_id"),
            "chat_template_is_chatml": bool(tmpl and "<|im_start|>" in tmpl),
            "context_length": field("llama.context_length"), "block_count": field("llama.block_count")}


def convert(cfg, mdir, out, llama_cpp):
    quant, commit = ensure_llama_cpp(llama_cpp)
    d = cfg["deployment"]
    f16, q4 = os.path.join(out, d["gguf_f16_name"]), os.path.join(out, d["gguf_q4_name"])
    sh([sys.executable, os.path.join(llama_cpp, "convert_hf_to_gguf.py"), mdir, "--outfile", f16, "--outtype", "f16"])
    sh([quant, f16, q4, d["quantization"]])
    info = {"llama_cpp_commit": commit,
            "f16": {"file": os.path.basename(f16), "bytes": os.path.getsize(f16), "gib": round(os.path.getsize(f16) / 1024 ** 3, 3),
                    **gguf_info(f16)},
            "q4_k_m": {"file": os.path.basename(q4), "bytes": os.path.getsize(q4), "gib": round(os.path.getsize(q4) / 1024 ** 3, 3),
                       "mb": round(os.path.getsize(q4) / 1e6, 1), "sha256": sha256(q4), **gguf_info(q4)}}
    info["q4_vs_f16_size_ratio"] = round(info["q4_k_m"]["bytes"] / info["f16"]["bytes"], 3)
    ok = info["q4_k_m"]["architecture"] == "llama" and info["q4_k_m"]["chat_template_is_chatml"] and info["q4_k_m"]["eos_token_id"] == 2
    info["verified"] = bool(ok)
    json.dump(info, open(os.path.join(DEP, "gguf_info.json"), "w"), indent=2)
    print(json.dumps(info, indent=2))
    if not ok:
        raise SystemExit("GGUF verification failed: see gguf_info.json")
    return q4, info


def write_modelfiles(cfg, out):
    name = cfg["deployment"]["gguf_q4_name"]
    text = modelfile_text(cfg, f"./{name}")
    open(os.path.join(out, "Modelfile"), "w").write(text)                       # next to the GGUF file
    open(folder("deployment", "Modelfile"), "w").write(text)                     # copy in the repository


def push_gguf(cfg, out, info, adapter):
    from shared.hub import upload_folder
    repo = cfg["hub"]["gguf_repo"]
    q = info["q4_k_m"]
    card = f"""---
base_model: {cfg['model']['model_id']}
license: apache-2.0
language: [en]
tags: [gguf, ollama, nutrition, q4_k_m]
---

# {repo.split('/')[-1]}

`{cfg['model']['model_id']}` fine-tuned on the team's nutrition SFT pairs (adapter `{adapter}`), merged into the
fp16 base and quantized to **{cfg['deployment']['quantization']}** with llama.cpp (commit `{info['llama_cpp_commit'][:10]}`).
File `{q['file']}`: {q['mb']} MB (sha256 `{q['sha256'][:16]}...`), {q['q4_vs_f16_size_ratio'] if 'q4_vs_f16_size_ratio' in q else info['q4_vs_f16_size_ratio']} of the F16 size.

## Run with Ollama

```bash
hf download {repo} {q['file']} Modelfile --local-dir .
ollama create {cfg['deployment']['ollama_model_name']} -f Modelfile
ollama run {cfg['deployment']['ollama_model_name']} --verbose
```

The Modelfile uses SmolLM2's ChatML template, the same system prompt as training, stop at `<|im_end|>`,
temperature 0 and at most {cfg['generation']['max_new_tokens']} new tokens.

Course project DS493, Phase 3. A student research model: it can give wrong nutrition values and must not be
used for dietary or medical advice. Data: USDA FoodData Central (CC0), Open Food Facts (ODbL 1.0).
"""
    res = upload_folder(cfg, out, repo, card, allow_patterns=[q["file"], "Modelfile", "README.md"],
                        commit_message=f"{cfg['deployment']['quantization']} GGUF + Modelfile")
    json.dump(res, open(os.path.join(DEP, "hub_upload_gguf.json"), "w"), indent=2)
    print("uploaded:", res["url"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None, help="adapter folder or Hub repo (default: deployment_choice.json)")
    ap.add_argument("--out", required=True, help="folder for merged weights and GGUF files (e.g. on Google Drive)")
    ap.add_argument("--llama-cpp", default="/content/llama.cpp")
    ap.add_argument("--skip-merge", action="store_true")
    ap.add_argument("--skip-gguf", action="store_true")
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    set_seed(cfg["project"]["seed"])
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(DEP, exist_ok=True)
    adapter = a.adapter
    if adapter is None:
        choice = json.load(open(rp("eval", "deployment_choice.json")))
        adapter = choice["adapter"]
    mdir = os.path.join(a.out, "merged") if a.skip_merge else merge(cfg, adapter, a.out)
    write_modelfiles(cfg, a.out)
    if not a.skip_gguf:
        q4, info = convert(cfg, mdir, a.out, a.llama_cpp)
    else:
        info = json.load(open(os.path.join(DEP, "gguf_info.json")))
    if a.push:
        push_gguf(cfg, a.out, info, adapter)


if __name__ == "__main__":
    main()
