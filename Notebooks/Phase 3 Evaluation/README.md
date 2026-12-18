# Phase 3 evaluation

Every Phase 3 model is scored on the same 30 test questions (`Data/test_questions.csv`, unchanged) with greedy
decoding, at most 96 new tokens and the Phase 2 scoring code: 18 key-value and 4 should-decline questions are scored
automatically, and 8 open questions are hand-graded 1 / 0.5 / 0 by two graders.

## Notebooks and code

| File | What it does |
|---|---|
| `10_evaluation.ipynb` | cost table, loss curves, deployment choice, grading sheets; after grading, collects the grades |
| `12_scoreboard_and_errors.ipynb` | scoreboard, error analysis, report |
| `Code/score.py` | answers the 30 questions with one model (Transformers, or Ollama's API) and scores them |
| `Code/make_grading_sheets.py` | blind sheets for the two graders (no model names, shuffled) |
| `Code/collect_grades.py` | merges both graders' grades into every model's results, reports agreement, and writes one sheet per model to `Manual Grading Sheets/` |
| `Code/compare_runs.py` | cost table, loss curves, Unsloth vs QLoRA, and the LoRA / QLoRA deployment choice |
| `Code/build_scoreboard.py` | adds the Phase 3 rows to `Results/SCOREBOARD.md` (the Phase 2 part stays unchanged) |
| `Code/error_analysis.py` | labels every wrong answer of the best model by explicit rules, with evidence |
| `Code/make_figures.py` | `Figures10/model_accuracy.png`: accuracy of every model, split by question type |

## Results

| Folder | Contents |
|---|---|
| `Results/Grading/` | the two graders' sheets, `key.csv` (which model gave which answer), `resolved.csv` (disagreements settled by discussion), `final_grades.csv`, `agreement.json`, rubric |
| `Results/Analysis/` | scoreboard data, error analysis, LoRA / QLoRA and fp16 / GGUF answer differences |
| `Results/Evaluation/` | `deployment_choice.json` |
| `Results/Pipeline Checks/` | CPU checks of the pipeline with the untuned model (not results of the fine-tuned models) |

Each model's own answers and scores (`results_<model>.csv`, `metrics_<model>.json`) are in its folder:
`Instruct Model` (zero-shot, 3-shot), `LoRA`, `QLoRA` (and the ablation runs), `Unsloth`, `Local Deployment`
(merged fp16 and the laptop GGUF).
