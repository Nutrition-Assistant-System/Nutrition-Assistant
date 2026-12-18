# Nutrition and Food Label Assistant

Team project for DS493 *Building LLM Systems* (Ayah Batayneh, Lama Emran, Majd Aleyadeh). An English-language
assistant that answers questions about nutrition values, serving sizes and allergens from USDA FoodData Central and
Open Food Facts data, and declines medical advice and questions its data cannot answer. The project is one product
built over the course phases, all in this repository:

| Phase | Brief | What we did | Where |
|---|---|---|---|
| 1 | Problem and data | problem definition, 988 nutrition records (USDA + Open Food Facts), 30 frozen test questions | `Data/` |
| 2 | Train a small model and evaluate it | GPT-2 small and SmolLM2-135M: base → continued pretraining → SFT on 894 pairs; scored on the 30 questions | `Notebooks/`, `Manual Grading Sheets/`, `Results/SCOREBOARD.md` |
| 3 | LoRA, QLoRA and local deployment | SmolLM2-1.7B-Instruct fine-tuned with LoRA, QLoRA and Unsloth; best model merged, quantized to Q4_K_M GGUF and run in Ollama on a laptop | `Notebooks/` (folders below), `Manual Grading Sheets/`, `Results/` (final commit tagged `phase-3`) |

Scoreboard of Phases 2 and 3: **[`Results/SCOREBOARD.md`](Results/SCOREBOARD.md)** (the Phase 2 part is unchanged; the Phase 3
rows are added below it). Phase 3 report: [`Results/Phase 3 Report/report.pdf`](<Results/Phase 3 Report/report.pdf>).

## Phase 3

Phase 3 follows the Phase 2 layout: one folder per model under `Notebooks/`, each with its numbered notebooks
(continuing from Phase 2's 01-03), its `Code/`, its `Results/` and a numbered figures folder.

| Folder | Notebooks | What is in it | Figures |
|---|---|---|---|
| [`Notebooks/Phase 3 Shared Code/`](<Notebooks/Phase 3 Shared Code>) | | code used by every Phase 3 folder, written once (`shared/`), `config.yaml` with every setting, requirements, unit tests, [code guide](<Notebooks/Phase 3 Shared Code/README.md>) | |
| [`Notebooks/Instruct Model/`](<Notebooks/Instruct Model>) | 04, 05 | data preparation for SmolLM2-1.7B-Instruct (messages format, 760/134 split, leakage checks), zero-shot and 3-shot baselines | |
| [`Notebooks/LoRA/`](Notebooks/LoRA) | 06, 07 | memory estimate before training, LoRA training (`train_lora.py`; `--load-4bit` gives QLoRA), LoRA results | `Figures06` |
| [`Notebooks/QLoRA/`](Notebooks/QLoRA) | 08, 08b | QLoRA training and results, cost table and loss curves (LoRA vs QLoRA), rank / learning-rate ablation | `Figures08` |
| [`Notebooks/Unsloth/`](Notebooks/Unsloth) | 09 | QLoRA with Unsloth (`train_unsloth.py`) and its comparison with QLoRA | `Figures09` |
| [`Notebooks/Phase 3 Evaluation/`](<Notebooks/Phase 3 Evaluation>) | 10, 12 | `score.py` (any model, also the local Ollama API), hand grading, scoreboard, error analysis | `Figures10` |
| [`Notebooks/Local Deployment/`](<Notebooks/Local Deployment>) | 11 | merge, GGUF conversion (`merge_and_convert.py`), `Modelfile`, laptop benchmark ([instructions](<Notebooks/Local Deployment/README.md>)) | `Figures11` |
| `Notebooks/Phase3_Colab_T4_all_stages.ipynb` | all | the whole Colab pipeline in one notebook (about 2 hours on a free T4) | |
| `Manual Grading Sheets/` | | one sheet per Phase 3 model (`*_smol17b.csv`), same format as Phase 2 | |
| `Results/` | | `SCOREBOARD.md`, `Phase 3 Report/` (report and the script that builds it) | |

### Environment

* **Colab T4:** `pip install -r "Notebooks/Phase 3 Shared Code/requirements.txt"` (transformers 5.27.1, peft 0.22.0,
  bitsandbytes 0.51.0, on Colab's PyTorch). Unsloth needs a fresh runtime and `requirements-unsloth.txt`.
* **Laptop:** Ollama (<https://ollama.com/download>), Python 3.9+, `pip install -r "Notebooks/Phase 3 Shared Code/requirements-laptop.txt"`.
* **Secrets:** `HF_TOKEN` in Colab Secrets (never printed or saved). Checkpoints go to Google Drive
  (`MyDrive/nutrition-assistant/phase3/`), so a disconnect loses nothing.

### Reproduce Phase 3

Open the notebooks in order (04 → 12), or run the scripts from the repository root:

```bash
python "Notebooks/Instruct Model/Code/prepare_data.py"                 # split, leakage, few-shot, tokenizer checks
python "Notebooks/LoRA/Code/estimate_memory.py"                        # memory estimate, before training
python "Notebooks/Phase 3 Evaluation/Code/score.py" --key zeroshot     # baselines (also --key threeshot --fewshot)
python "Notebooks/LoRA/Code/train_lora.py" --push                      # LoRA, 144 steps (add --smoke for a 20-step test)
python "Notebooks/LoRA/Code/train_lora.py" --load-4bit --push          # QLoRA
python "Notebooks/Unsloth/Code/train_unsloth.py" --push                # Unsloth (fresh runtime)
python "Notebooks/Phase 3 Evaluation/Code/score.py" --key lora --adapter <drive>/lora/best_adapter
python "Notebooks/Phase 3 Evaluation/Code/compare_runs.py"             # cost table, loss curves, deployment choice
python "Notebooks/Local Deployment/Code/merge_and_convert.py" --adapter <drive>/lora/best_adapter --out <drive>/deploy --push
python "Notebooks/Local Deployment/Code/local_benchmark.py" --gguf-dir <folder with GGUF + Modelfile>   # on the laptop
python "Notebooks/Phase 3 Evaluation/Code/collect_grades.py"           # after hand grading
python "Notebooks/Phase 3 Evaluation/Code/build_scoreboard.py"
python "Notebooks/Phase 3 Evaluation/Code/error_analysis.py"
python "Results/Phase 3 Report/build_report.py"                        # report.md / .docx / .pdf
python -m pytest "Notebooks/Phase 3 Shared Code/tests" -q
```

### Phase 3 models on Hugging Face (private organization `nutrition-assistant-team`)

| Model | Repository | Content |
|---|---|---|
| LoRA adapter | [nutrition-assistant-lora](https://huggingface.co/nutrition-assistant-team/nutrition-assistant-lora) | best-validation-loss adapter + model card |
| QLoRA adapter | [nutrition-assistant-qlora](https://huggingface.co/nutrition-assistant-team/nutrition-assistant-qlora) | best-validation-loss adapter + model card |
| GGUF | [nutrition-assistant-gguf](https://huggingface.co/nutrition-assistant-team/nutrition-assistant-gguf) | Q4_K_M file + Modelfile |

Each upload is recorded in a `hub_upload*.json` file next to the model's results. All numbers come from the team's
Colab T4 runs, two graders' hand grades and the laptop benchmark; nothing is estimated.

## Phase 2

Phase 2 brief: **Train a Small Model and Evaluate It**. The text below is the Phase 2 README, unchanged except that
its headings moved one level down.

Team project for the course *Building LLM Systems*, Phase 2: **Train a Small Model and Evaluate It**.

We train two small language models, **GPT-2 small (124M)** and **SmolLM2-135M**, through the same three stages and test them on the same 30 questions:

1. **Base**: the pretrained model plus three project chat tokens, no training  
2. **CPT**: continued pretraining on nutrition text  
3. **SFT**: supervised fine-tuning on question-answer pairs

All three versions of a model use the same prompt, the same greedy decoding and the same scoring, so the results are directly comparable. GPT-2 small is the main pipeline model; SmolLM2-135M is a comparison run with the same data and settings.

### Trained models on Hugging Face

The trained models are in the private Hugging Face organization `nutrition-assistant-team`. Each repository contains the model weights, the tokenizer with the chat template, and a model card with the training setup and scores. The course instructor has read access.

| Model | Base model | Repository | Held-out perplexity | Accuracy | Refusal accuracy |
| :---- | :---- | :---- | :---- | :---- | :---- |
| CPT | GPT-2 small (124M) | [nutrition-assistant-cpt](https://huggingface.co/nutrition-assistant-team/nutrition-assistant-cpt) | 5.75 | 2.5% | 0.0% (0/4) |
| SFT | GPT-2 small (124M) | [nutrition-assistant-gpt2-small-sft](https://huggingface.co/nutrition-assistant-team/nutrition-assistant-gpt2-small-sft) | 8.47 | 15.0% | 75.0% (3/4) |
| CPT (comparison run) | SmolLM2-135M | [nutrition-assistant-smollm2-cpt](https://huggingface.co/nutrition-assistant-team/nutrition-assistant-smollm2-cpt) | 3.51 | 1.7% | 0.0% (0/4) |
| SFT (comparison run) | SmolLM2-135M | [nutrition-assistant-smollm2-135m-sft](https://huggingface.co/nutrition-assistant-team/nutrition-assistant-smollm2-135m-sft) | 4.55 | 20.8% | 100.0% (4/4) |

The SmolLM2 SFT results are included above and in the scoreboard. A Hugging Face repository link for this checkpoint was not present in the supplied repository files, so no link is listed here.

#### Load a model

The repositories are private, so log in first with a Hugging Face token that has access to the organization. Store the token in Colab or Kaggle secrets. Never put it in code or commit it to GitHub.

```py
from google.colab import userdata
from huggingface_hub import login
from transformers import AutoTokenizer, AutoModelForCausalLM

login(userdata.get("HF_TOKEN"))

repo = "nutrition-assistant-team/nutrition-assistant-cpt"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo)

prompt = tok.apply_chat_template(
    [{"role": "user", "content": "What are good sources of protein?"}], tokenize=False
)
out = model.generate(**tok(prompt, return_tensors="pt"), max_new_tokens=96,
                     eos_token_id=[50256, 50259], pad_token_id=50256)
print(tok.decode(out[0]))
```

The chat template produces the training prompt (see *Prompt format*). The stop ids above are for GPT-2 (`<|endoftext|>` 50256, `<|end|>` 50259); for SmolLM2 use `[0, 49154]`. Only the SFT models have learned to answer in this format and stop at `<|end|>`; Base and CPT models continue the text.

These are student research models: they do not give reliable nutrition values (see *Results*) and must not be used for dietary or medical advice.

### Results

Full results, the scoring rules and the hand grades are in [`Results/SCOREBOARD.md`](Results/SCOREBOARD.md). For each model, the three versions were scored on the same 30 test questions in one `score.py` run on a Tesla T4.

#### GPT-2 small (124M)

| Version | Held-out perplexity | Accuracy | Refusal accuracy | Avg. latency (s) |
| :---- | :---- | :---- | :---- | :---- |
| Base | 12.29 | 0.0% (0/30) | 0.0% (0/4) | 1.00 |
| \+ CPT | 5.75 | 2.5% (0.75/30) | 0.0% (0/4) | 0.98 |
| \+ SFT | 8.47 | 15.0% (4.5/30) | 75.0% (3/4) | 0.31 |

#### SmolLM2-135M

| Version | Held-out perplexity | Accuracy | Refusal accuracy | Avg. latency (s) |
| :---- | :---- | :---- | :---- | :---- |
| Base | 7.00 | 0.0% (0/30) | 0.0% (0/4) | 3.17 |
| \+ CPT | 3.51 | 1.7% (0.5/30) | 0.0% (0/4) | 2.50 |
| \+ SFT | 4.55 | 20.8% (6.25/30) | 100.0% (4/4) | 1.12 |

- **Accuracy** is the mean score over all 30 questions: 18 key-value questions and 4 should-decline questions are scored automatically; 8 open questions are graded 1 / 0.5 / 0 by two team members (sheets in `Manual Grading Sheets/`).  
- **Held-out perplexity** is computed over each model's original vocabulary, so the three added chat tokens do not change it. Per-token perplexities of the two models are **not** comparable with each other because their tokenizers differ; the scoreboard gives a word-level perplexity for that comparison.  
- Neither model gets a single key nutrition value right (0 of the 18 key-value questions at every stage). The SFT gains come from the answer format, from declining out-of-scope questions and from partly correct comparison answers.

### Prompt format

Every model, in training and in evaluation, uses one template:

```
<|user|> {question}
<|assistant|>
```

The target is  `{answer}<|end|>`; the loss is computed on the answer tokens only. The three project tokens `<|user|>`, `<|assistant|>` and `<|end|>` are added once to each tokenizer, before the base model is evaluated, and kept unchanged through CPT and SFT (ids 50257-50259 for GPT-2, vocabulary 50,260; ids 49152-49154 for SmolLM2, vocabulary 49,155). The template is saved as the chat template in each Hugging Face tokenizer. Each checkpoint records the fingerprint of the checkpoint it was trained from, so the chain Base → CPT → SFT can be checked.

### Data

Built from 988 nutrition records:

- 208 generic foods from USDA FoodData Central (SR Legacy, April 2018), public domain (CC0 1.0)  
- 780 packaged products from Open Food Facts, ODbL 1.0 (© Open Food Facts contributors)

| File | Content |
| :---- | :---- |
| `Data/foods_and_products.csv` | the merged 988 records |
| `Data/CPT/train.txt` | 889 documents for continued pretraining (90%) |
| `Data/CPT/heldout.txt` | 99 documents for held-out perplexity (10%, split by document) |
| `Data/SFT/sft_pairs.jsonl` | 894 question-answer pairs for SFT, none from test items |
| `Data/SFT/sft_handcheck_results_v2.csv` | the AI-assisted check of 59 sampled SFT pairs |
| `Data/test_questions.csv` | the 30 test questions (frozen; checked by fingerprint before every run) |

The test questions are for evaluation only: do not train on them.

#### Data licence and attribution

The files in `Data/` contain information from [Open Food Facts](https://openfoodfacts.org), which is made available here under the [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Individual contents are under the [Database Contents License (DbCL) 1.0](https://opendatacommons.org/licenses/dbcl/1-0/). Because they are derived from Open Food Facts, the files in `Data/` are shared under the **ODbL 1.0**.

They also contain public-domain data (CC0 1.0) from U.S. Department of Agriculture, Agricultural Research Service, [FoodData Central](https://fdc.nal.usda.gov) (SR Legacy, 2018).

**Changes made by the team:** products were filtered and cleaned, merged with the USDA foods into one table with common units, converted into text documents for continued pretraining, and used to generate question-answer pairs and test questions from templates. The method is in `Notebooks/prepare_data_FINAL_V2.ipynb`.

### Repository structure

```
Data/                              merged data, CPT corpus, SFT pairs, SFT hand-check, test questions
Notebooks/
  prepare_data_FINAL_V2.ipynb      data preparation
  config.yaml                      settings for the GPT-2 pipeline
  config_smollm2.yaml              settings for the SmolLM2 comparison
  Base Model/
    GPT/                           01 notebook, error analysis & reflection notebook, metrics, run manifest
    SmolLM2/                       01 notebook, error analysis & reflection notebook, metrics, run manifest
    Figures01/                     base-model figures
  Continued-PreTraining/
    GPT/                           02 notebook; src/ with CPT metrics, loss curve, completions, manifest
    SmolLM2/                       02 notebook; src/ with CPT metrics, results, loss curve, completions, manifest
    Figures 02/                    CPT figures (GPT and SMOL)
  Supervised Fine-Tuning/
    03_sft_model.ipynb             SFT training and evaluation for GPT-2 Small and SmolLM2-135M
    GPT/
      Figures/                     SFT training and evaluation figures
      Results/
        Evaluation/                evaluation results, metrics, error analysis, score manifest
        Training/                  training metrics, loss history, split, masking example, samples, manifest
    SmolLM2/
      Code/                        SFT training and evaluation scripts, shared src utilities
      Figures/                     SFT training and evaluation figures
      Results/
        Evaluation/                evaluation results, metrics, error analysis, score manifest
        Training/                  training metrics, loss history, split, masking example, samples, manifest
Manual Grading Sheets/             hand grades of the 8 open questions, per model and stage
Results/SCOREBOARD.md              final scoreboard for both models
```

The scripts `train_cpt.py`, `train_sft.py` and `score.py` and the shared code (`prompting_tokens.py`, `scoring.py`) are written and run by the notebooks, so each notebook is self-contained.

### How to run

The notebooks run in Google Colab on a free T4 GPU. Run them in order: `01` (base), `02` (CPT), `03` (SFT). Settings are in `Notebooks/config.yaml` (GPT-2) and `Notebooks/config_smollm2.yaml` (SmolLM2); the random seed is fixed (42). Checkpoints are saved to Google Drive and are not stored in this repository.

Secrets are read from Colab Secrets by name; do not commit their values:

| Secret name | Use |
| :---- | :---- |
| `HF_TOKEN` | upload to and load from the private Hugging Face organization |

