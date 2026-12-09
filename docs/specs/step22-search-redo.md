# Step 22: larger question sets and a redo of the search choices

Status: approved 2026-12-09, scope A (search methods, reranker and chunk size; no re-run of steps 2a to 3). The paid question generation waits for approval of its cost.

## Goal

The search choices in steps 1 to 5 were made on 53 development questions and checked on 25 test questions. With 25, only differences of about 0.1 to 0.15 in nDCG@5 are measurable, every question has one correct chunk, and chunk size was never tested. Build larger, harder dev and test sets, redo the search choices on the new dev set, and check the result once on the new test set.

## Non-goals

- Re-running steps 2a to 3 (table reading, sentence cuts, identical chunks). The old chunking code was replaced, and these changes were kept for cleaner answer text, not search scores.
- Step 7 (chunk notes). The notes exist only for today's chunks.
- Conversation and follow-up questions. The API takes one question with no history, so a follow-up can't be answered yet.
- Ambiguous questions such as `q046` ("punkt 5.3" with no policy named). The right behavior is to ask which policy, an answer-level check.
- Changing `data/retrieval_eval.jsonl` or the existing scores.
- Answer evaluation (step 21).

## Question sets

File: `data/retrieval_eval2.jsonl`, splits `dev2` and `test2`:

| Kind | `dev2` | `test2` | Correct when |
| :--- | ---: | ---: | :--- |
| Single chunk, the three existing types | 90 (30 each) | 60 (20 each) | The answer sentence is in a result (scorer version 2) |
| Two chunks, same policy | 40 | 25 | Every answer sentence is in the top 5 |
| Comparison across two policies, same topic | 20 | 15 | Every answer sentence is in the top 5 |
| Total | 150 | 100 | |

- Chunks are split before planning: 40% of each policy's chunks (65 of 164) serve only `test2`, the rest (99) only `dev2`. So no chunk serves both splits. Within a split, a chunk can serve up to about 6 questions of different kinds.
- Source chunks for single questions: one policy at a time, fixed seed 42. Chunks that hold an existing question's answer sentence come last.
- Two-chunk pairs: an anchor chunk and the closest chunk of the same policy by embedding, skipping its neighbors (they overlap) and near-duplicate texts.
- Comparison pairs: an anchor chunk and the closest chunk of another policy by embedding, skipping near-duplicate texts. 80% of them stay within one product family (home contents Standard and Topp; car liability and comprehensive), since comparing unrelated products rarely makes a real question. The other 20% must cross families, where shared terms such as legal aid can make a fair question.
- An LLM reviews every pair in the check and drops pairs that don't make a sensible question.
- Extra comparison questions (added after the review dropped 14 of 35): `generate-extra` adds same-family pairs with cosine similarity of at least 0.84, most similar first, each chunk in one new pair at most. In the first set, 12 of the 14 dropped pairs were below 0.83. The pool allows 15 such pairs in `dev2` and 6 in `test2`; 8 and 6 are generated.
- Hand check: you check 10 `test2` questions instead of 20.
- Wording: plain Norwegian user language. A question that repeats 4 or more words in a row from a source chunk is regenerated once, then reworded by an LLM. So there is one wording, not two.
- Answer sentences: the generator copies the shortest text that answers each part, at most 200 characters. Code checks that each one is in its own source chunk word for word; an LLM fixes or drops the rest. Scoring doesn't depend on chunk ids, so the same answers work for every chunk size.

## Checks

- An LLM checks all 250: the question is answerable from its chunks, the answer sentences are right, the kind is right. Bad questions are dropped with a reason.
- You check a random sample of 10 kept `test2` questions (seed 42): keep or drop. The share you drop is reported.

## Experiments on `dev2`

In this order, each on the best setting so far:

1. Search method: `vector`, `bm25`, `hybrid`, `hybrid_bm25`, on today's chunks (1,200 characters, 200 overlap).
1. Chunk size: 600 (overlap 100), 1,200 (200) and 2,000 (300) characters, with the best method from 1. `ingest` gets `--chunk-size` and `--overlap`. Each size is re-embedded (Gemini free tier) into the local database only, and 1,200 is restored at the end. The hosted demo isn't touched.
1. Reranker (`bge-reranker-v2-m3`) on the best method and size.

Metrics: nDCG@5 and Hit@5 for single-chunk questions; `all@5` (every answer sentence in the top 5) and nDCG@5 of the first one found for two-chunk and comparison questions, reported apart. Smaller chunks put less text in the top 5, so for chunk size the report also gives Hit@k at about equal text: top 10 for 600, top 5 for 1,200, top 3 for 2,000.

A change is kept when it is ahead on single-chunk nDCG@5 and its 95% interval is above zero, or when it is equal and cheaper. With about 85 kept single-chunk questions, differences of roughly 0.06 to 0.08 should be measurable.

## Final check on `test2`

Run once, after all choices are written down: the chosen setup, `bm25` and `vector` as baselines, and the deployed `hybrid_bm25` at 1,200 if the choice differs. Paired comparisons with bootstrap intervals.

## Cost

- Generation: 250 calls, plus one retry per question that copies its excerpt, with the simulator model (`gpt-5-nano`): about $0.07 to $0.10.
- Embeddings: about 250 queries and about 500 chunk embeddings for the two new sizes, Gemini free tier.
- Reranker: no API cost; about 1 hour of CPU on `dev2` and 40 minutes on `test2`.
- These LLM checks run outside the scripts.

## Known flaws

- An LLM writes all questions, so both sets share its style.
- An LLM picks the pairs and the answer sentences, and checks its own choices. Your 20-question sample is the only independent check.
- Chunk size is tested at three points with a fixed overlap ratio; other overlaps aren't tested.

## Acceptance criteria

1. `generate` writes the counts above, saves each question as it arrives, continues after a failure and refuses to overwrite the file.
1. Unit tests for `all@5`, Hit@k at equal text, pair picking, the repeat-word rule and `--chunk-size`/`--overlap`. No API call, no database.
1. Every experiment is a logged run on `dev2`; the `test2` runs happen once, after the choices are written down.
1. A report section: the experiment table on `dev2`, the final `test2` comparison, the drop rate in your sample, and what changes in the README and, if the choice changes, in the API default.
