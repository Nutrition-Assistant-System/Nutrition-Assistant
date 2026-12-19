"""Answer generation for every Phase 3 model through one interface.

Backends
  hf      Transformers model (base, base + LoRA/QLoRA adapter, or merged folder), greedy decoding
  openai  any OpenAI-compatible server (Ollama http://localhost:11434/v1, LM Studio :1234/v1),
          temperature 0; standard library only, so the laptop needs no extra packages
Both build the same messages (system prompt + optional few-shot turns + question) and cut the
answer at the same stop strings, with the same maximum answer length.
"""
import json, time, urllib.request

from .data import prompt_messages


def clean_answer(text, stop_strings):
    for s in stop_strings:
        i = text.find(s)
        if i != -1:
            text = text[:i]
    return text.strip()


# ---------------------------------------------------------------------------------------------
# Transformers backend
# ---------------------------------------------------------------------------------------------
class HFBackend:
    def __init__(self, cfg, model_path=None, adapter=None, load_4bit=False, dtype=None, device=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.cfg, self.torch = cfg, torch
        mid = model_path or cfg["model"]["model_id"]
        rev = None if model_path else cfg["model"]["revision"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if dtype is None:
            dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(mid, revision=rev)
        kw = {"dtype": dtype}
        if load_4bit:
            from transformers import BitsAndBytesConfig
            q = cfg["training"]["qlora"]
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type=q["bnb_4bit_quant_type"],
                bnb_4bit_compute_dtype=getattr(torch, q["bnb_4bit_compute_dtype"]),
                bnb_4bit_use_double_quant=q["bnb_4bit_use_double_quant"])
            kw["device_map"] = {"": 0}
        self.model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, **kw)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        if not load_4bit:
            self.model.to(self.device)
        self.model.eval()
        self.eos_id = self.tok.convert_tokens_to_ids(cfg["model"]["eos_token"])
        self.description = {"backend": "hf", "model": mid, "revision": rev, "adapter": adapter,
                            "load_4bit": load_4bit, "dtype": str(dtype), "device": self.device}

    def generate(self, messages):
        torch, g = self.torch, self.cfg["generation"]
        enc = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=g["max_new_tokens"], do_sample=False, num_beams=1,
                                      repetition_penalty=g["repetition_penalty"], eos_token_id=[self.eos_id],
                                      pad_token_id=self.eos_id)
        if self.device == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        new = out[0, enc["input_ids"].shape[1]:].tolist()
        stopped = bool(new) and new[-1] == self.eos_id
        text = self.tok.decode(new, skip_special_tokens=False)
        return clean_answer(text, self.cfg["model"]["stop_strings"]), {
            "new_tokens": len(new), "stopped_at_stop_token": stopped, "latency_s": round(dt, 4),
            "prompt_tokens": int(enc["input_ids"].shape[1])}


# ---------------------------------------------------------------------------------------------
# OpenAI-compatible backend (Ollama / LM Studio)
# ---------------------------------------------------------------------------------------------
class OpenAIBackend:
    def __init__(self, cfg, base_url, model_name, api_key="ollama", timeout=600):
        self.cfg, self.base_url, self.model_name = cfg, base_url.rstrip("/"), model_name
        self.api_key, self.timeout = api_key, timeout
        self.description = {"backend": "openai", "base_url": self.base_url, "model": model_name}

    def _post(self, path, payload):
        req = urllib.request.Request(self.base_url + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode())

    def generate(self, messages):
        g = self.cfg["generation"]
        payload = {"model": self.model_name, "messages": messages, "temperature": 0,
                   "max_tokens": g["max_new_tokens"], "seed": g["seed"],
                   "stop": self.cfg["model"]["stop_strings"]}
        t0 = time.perf_counter()
        r = self._post("/chat/completions", payload)
        dt = time.perf_counter() - t0
        ch = r["choices"][0]
        usage = r.get("usage") or {}
        text = ch["message"].get("content") or ""
        return clean_answer(text, self.cfg["model"]["stop_strings"]), {
            "new_tokens": usage.get("completion_tokens"), "stopped_at_stop_token": ch.get("finish_reason") == "stop",
            "latency_s": round(dt, 4), "prompt_tokens": usage.get("prompt_tokens")}


def answer_questions(backend, tests, system_prompt, fewshot=None, warmup=True, log=print):
    """THE generation loop for every model: same messages, same order, one question at a time."""
    rows = []
    if warmup:
        backend.generate(prompt_messages("How much protein is in 100 g of rice?", system_prompt, fewshot))
    for r in tests.to_dict("records"):
        ans, meta = backend.generate(prompt_messages(r["question"], system_prompt, fewshot))
        rows.append({**r, "model_answer": ans, **meta})
        log(f"  Q{r['id']:>2}: {ans[:110]!r}")
    return rows
