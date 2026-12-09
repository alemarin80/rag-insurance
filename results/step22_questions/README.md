# Question review records

How the 217 questions in `data/retrieval_eval2.jsonl` were made and checked. Each question row also carries its own history (`check`, `recheck`, `drop_reason`, `question_before_recheck`, `answers_before_recheck`).

| File | What it holds |
| :--- | :--- |
| `first_review_decisions*.json` | First review of the 250 generated questions by an LLM reviewer: keep, fix or drop |
| `recheck_instructions.txt` | Instructions for the strict re-check by a second LLM reviewer (gpt-6.2-sol); the rubric is in `src/evals/retrieval_eval2.py` |
| `recheck_calibration.jsonl` | Re-check verdicts on the 10 hand-checked test questions |
| `recheck_batch*.jsonl`, `recheck_retry.jsonl` | Re-check verdicts and fixes for the other 218 questions, and a second try on 5 fixes that failed validation |
| `extra_generation_instructions.txt` | Instructions for the extra two-chunk and comparison test questions |
| `extra_written*.jsonl` | The extra questions written by the second reviewer model, or the tasks it skipped |
| `extra_review.jsonl` | A separate review pass over those extra questions |

The second reviewer saw the questions and their chunks in the prompt and used no tools.
