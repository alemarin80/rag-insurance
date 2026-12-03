# Step 6: generation evaluation

Status: approved 2026-11-29.

## Goal

Measure the answers, not only the search: is the answer right, does it cite the right policy, does it refuse when the policies don't answer, and what does it cost. Human grades are the reference. Code checks run on every answer, and an LLM judge is measured against the human grades before anyone trusts it.

## Non-goals

- Changing the prompt, the generator model or `top_k`. This step sets a baseline only.
- Changing the API's default search method.
- Replacing the retrieval evaluation. Search is still scored there.

## Questions

- 15 answerable questions from `dev` in `data/retrieval_eval.jsonl`: 5 per type (`exact_lookup`, `messy_user`, `exclusion_edge`), drawn with a fixed seed from the questions that aren't dropped. Original wording. Each has an answer sentence and a gold policy.
- 5 trap questions that the policies don't answer: the 3 from `data/eval_set.json` plus 2 new hand-written ones, each checked by searching the PDF text for the key words. They go to `data/generation_eval.jsonl`, committed.

## Pipeline

- `ask_detailed()` unchanged: `hybrid_bm25`, top 5 chunks, one LLM call, JSON answer (`RagAnswer`: `is_covered_in_context`, `answer`, `citations` with `doc_name`, `page_number`, `quote`).
- The run stores, per question: the answer, the citations, the 5 chunks, tokens in and out, and latency. The run record stores the generator provider, model and effort, the prompt hash and the Git commit, as in the retrieval runs.

## Checks in code (every answer, no LLM)

| Check | Rule |
| :--- | :--- |
| Right policy | At least one citation's `doc_name` is a policy that contains the answer sentence. Citations of other policies are listed in the report, not failed |
| Quote is real | Each `quote` appears in one of the 5 chunks, after the same text cleanup the scorer uses. A quote shortened with "..." counts if its parts appear in order in one chunk |
| Page is real | Each cited `doc_name` and `page_number` belongs to one of the 5 chunks, including the extra source pages of merged copies |
| Cites the answer | At least one citation points to a chunk that contains the answer sentence |
| Context recall | The answer sentence is in one of the 5 chunks (Hit@5 on these 15) |
| Refusal | Traps: `is_covered_in_context` is false. Answerable: it is true |

Context precision isn't measured: each question has one labelled sentence, so a chunk without it isn't known to be useless. "Cites the answer" is the nearest measure.

## Human grades

- A CLI command `grade` shows each question, its answer sentence, the 5 chunks and the answer. You give one grade: `correct`, `partly` or `wrong`, plus a free-text note when it isn't `correct`. Traps are graded `correct` if the answer refuses.
- Grades go to `data/generation_grades.jsonl`, committed, keyed by question id and the run id, so a later run doesn't reuse old grades.

## LLM judge

- The judge from `run_eval.py`, given the answer sentence as a reference, grades the same 20 answers on the same three-level scale.
- Report agreement with the human grades: the share of exact matches and the list of disagreements. With 20 answers this shows only large gaps.

## Known flaws

- 20 answers measure only large differences. The numbers are a baseline, not a comparison.
- One person grades. There is no second grader to check the grades against.
- The 15 questions come from the same `dev` set used to tune search, so they favour today's search.
- "Right policy" can't tell whether the question meant a specific policy: most questions don't name one.

## Change after the first run (check version 2, 2026-11-29)

The first run scored right policy 4/15 and quote is real 10/15. In 8 of the 15 questions the answer sentence is in more than one policy, and the generator adds supporting citations from other policies. The generator also shortens quotes with "...". Both checks were too strict, so they were changed as in the table above and recomputed on the saved answers with the `recheck` command, with no new API calls. The run record keeps `rechecked_from_version: 1`.

## Cost

About 20 generator calls and 20 judge calls per run, about 1,700 tokens in and 550 out each (from the old evaluation). Embeddings are cached. Provider: OpenAI, `gpt-5-mini` answers and `gpt-5-nano` judges. The run is paid, so it starts only after a cost estimate from current prices is approved.

## Acceptance criteria

1. Unit tests for each code check with fixed answers and chunks. They call no API.
1. One run is logged with all checks, tokens, latency and cost.
1. You grade the 20 answers. The README gets the results, the judge agreement and the flaws.
1. The README's "Old end-to-end evaluation" section says step 6 replaces it.

## Judge version 2: the passage around the answer sentence

Status: approved 2026-11-29.

The first judge (`gpt-5-nano`) agreed with the human grades on 16 of 20 answers. In all 4 disagreements the human graded `correct`. In 2 (`q083`, `q092`) the answer sentence is an item under "Dekkes ikke", and the judge, seeing only the sentence, read it as covered. In the other 2 (`q029`, `q088`) the answer adds limits from the policy that the sentence alone doesn't show.

- One change: the judge prompt also gets the chunk that contains the answer sentence, taken from the run's chunk snapshot. If several chunks contain it, the first one in the source policy is used, otherwise the first one. The grading rules and the model stay the same. Traps are unchanged.
- The judge runs again on the same 20 saved answers. The human grades are reused, and no answers are regenerated.
- Judge grades go to a new file per version (`<run_id>.judge-v2.jsonl`), and the version 1 file is kept. `report` shows the agreement of both versions.

Known flaw: the change was designed after looking at the 4 disagreements, on the same 20 answers. The new agreement is therefore optimistic. A fair test needs answers the change wasn't designed on, for example the next run after a prompt change.

Cost: 20 judge calls, about $0.01 (the first judge run cost $0.011; the passage adds about 300 tokens per call).

Acceptance criteria:

1. A unit test: the judge prompt contains the passage for an answerable question, and no passage for a trap. No API call.
1. One judge run logged, and `report` shows both agreements and the remaining disagreements.
1. The README's judge section gets the result, with the known flaw.
