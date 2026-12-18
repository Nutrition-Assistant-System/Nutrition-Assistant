# Step 11: local deployment with Ollama

## On Colab (done by the all-stages notebook)

```bash
python "Notebooks/Local Deployment/Code/merge_and_convert.py" --out /content/deploy --push
# adapter = the one chosen in the Results/Evaluation folders of each model folder/deployment_choice.json (override with --adapter)
python "Notebooks/Phase 3 Evaluation/Code/score.py" --key merged_fp16 --model-path /content/deploy/merged
```

This merges the adapter into the fp16 base (`merge_and_unload()`), compares adapter and merged answers on 5 test
questions (`Results/Deployment/adapter_vs_merged.json`), converts with llama.cpp (`convert_hf_to_gguf.py --outtype f16`,
then `llama-quantize … Q4_K_M`), checks the GGUF metadata (`Results/Deployment/gguf_info.json`), writes the
`Modelfile`, uploads `nutrition-assistant-Q4_K_M.gguf` + `Modelfile` to
`nutrition-assistant-team/nutrition-assistant-gguf`, and copies both to `MyDrive/nutrition-assistant/phase3/deploy/`.

## On the laptop (about 10 minutes)

1. Install Ollama from <https://ollama.com/download> and start it (the app, or `ollama serve` in a terminal).
2. Get the project folder (unzip `nutrition-assistant-phase3-branch.zip`, or clone the repository) and the two files:

   ```bash
   cd <the unzipped project folder>
   pip install -r "Notebooks/Phase 3 Shared Code/requirements-laptop.txt"        # pandas, pyyaml
   mkdir -p ~/nutrition-gguf
   # either copy nutrition-assistant-Q4_K_M.gguf and Modelfile from Google Drive (phase3/deploy/) into ~/nutrition-gguf,
   # or download them from the private Hub repo (needs `pip install huggingface_hub` and a read token):
   hf download nutrition-assistant-team/nutrition-assistant-gguf nutrition-assistant-Q4_K_M.gguf Modelfile --local-dir ~/nutrition-gguf
   ```

3. Run the benchmark (registers the model in Ollama, scores all 30 questions through
   `http://localhost:11434/v1`, measures tokens/s, records the laptop's CPU, RAM and GPU):

   ```bash
   python "Notebooks/Local Deployment/Code/local_benchmark.py" --gguf-dir ~/nutrition-gguf --laptop-name "<laptop model>"
   ```

   On Windows use `%USERPROFILE%\nutrition-gguf` instead of `~/nutrition-gguf`.

4. Optional manual check (this is also what the demo video shows):

   ```bash
   ollama run nutrition-assistant --verbose
   >>> How much protein is in 100 g of whole milk?
   >>> How much protein should I eat per day to manage my kidney disease?
   ```

   `--verbose` prints the eval rate (tokens/s). The answer must end by itself, without `<|im_end|>` or a new
   `<|im_start|>` turn in the text; if it rambles, the template or stop token is wrong.

5. Send back `the Results folders of the Phase 3 model folders/` (it now contains `eval/results_gguf_q4.csv`, `eval/metrics_gguf_q4.json`,
   `deployment/laptop_benchmark.json`, `deployment/laptop_speed.csv`), or commit it.

## The Modelfile

Generated from `config.yaml` (do not edit by hand): `FROM ./nutrition-assistant-Q4_K_M.gguf`, SmolLM2's ChatML
template, the training system prompt, `stop "<|im_end|>"` and `stop "<|im_start|>"`, `temperature 0`,
`num_predict 96` (the evaluation's answer length), `repeat_penalty 1.0` (Ollama's default 1.1 would differ from
greedy decoding), `seed 42`. In a pipeline check with the base model, Ollama's prompt had exactly the same 107 tokens
as `apply_chat_template` (see `the Results folders of the Phase 3 model folders/pipeline_checks/README.md`).
