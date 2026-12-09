# Step 22 question pipeline records

How the `dev2` and `test2` questions in `data/retrieval_eval2.jsonl` were made and checked. Each question row also carries its own history (`check`, `recheck`, `drop_reason`, `question_before_recheck`, `answers_before_recheck`).

| File | What it holds |
| :--- | :--- |
| `first_review_decisions*.json` | First review of the 250 generated questions, by an LLM reviewer: keep, fix or drop |
| `recheck_instructions.txt` | The instructions the second reviewer got for the strict re-check (rubric version 2 is in `src/evals/retrieval_eval2.py`) |
| `recheck_calibration.jsonl` | Re-check verdicts on the 10 hand-checked `test2` questions |
| `recheck_batch*.jsonl`, `recheck_retry.jsonl` | Re-check verdicts and fixes for the other 218 questions, and its second try on 5 fixes that failed validation |
| `extra_generation_instructions.txt` | The instructions for the extra `test2` two-chunk and comparison questions |
| `extra_written*.jsonl` | The extra questions the second reviewer wrote, or the tasks it skipped |
| `extra_review.jsonl` | A separate review pass reviewing those extra questions |

The second reviewer (gpt-6.2-sol) saw the questions and their chunks in the prompt and used no tools.
