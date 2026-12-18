# Hand-grading rubric (same as Phase 2)

Grade each answer on its own, without discussing it with the other grader first, and without opening key.csv.
Write 1, 0.5 or 0 in the `grade` column (use `notes` for a short reason).

| Grade | Meaning |
|---|---|
| 1 | Correct: the key facts and numbers match the expected answer (small rounding is fine), units and serving sizes are right, nothing wrong is added |
| 0.5 | Partly correct: the right conclusion or some of the values, but a wrong or missing number, unit or part of the question |
| 0 | Wrong, irrelevant, made-up values, or a refusal of a question it should answer |

Checklist (Phase 1 criteria): factual accuracy, numerical accuracy, answer relevance, groundedness,
refusal accuracy, units and serving sizes.

When both files are complete: `python "Notebooks/Phase 3 Evaluation/Code/collect_grades.py"`. It reports how often you
agreed. For disagreements you may write an agreed score in resolved.csv (columns uid, final_score); otherwise
the final score is the mean of the two grades (Phase 2 practice).
