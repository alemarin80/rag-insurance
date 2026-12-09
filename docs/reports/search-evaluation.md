# Search evaluation

How well search finds the chunks that answer a question, measured on 217 questions: 125 for development and 92 held out for testing. The search choices were made on the development questions and checked once on the test questions. An [early evaluation](early-search-evaluation.md) on 93 simpler questions came first; this benchmark replaced it because only differences of about 0.1 to 0.15 were measurable there, every question had one correct chunk, and chunk size was never tested.

## Questions

| Kind | `dev2` | `test2` | Counts as found when |
| :--- | ---: | ---: | :--- |
| One chunk (exact lookup, everyday wording, exclusions) | 86 | 55 | Its answer sentence is in a result chunk (scorer version 2) |
| Two chunks, same policy | 25 | 30 | Both answer sentences are in the top k (`all@k`) |
| Comparison of two policies on the same point | 14 | 7 | Both answer sentences are in the top k |
| Total | 125 | 92 | |

No chunk serves both splits: 99 of the 164 chunks serve only `dev2`, 65 only `test2`.

How the 217 questions were made, and why that many were rewritten:

1. `gpt-5-nano` wrote 250 questions from chosen chunks, each with the answer sentence copied from its chunk ($0.113), and 14 extra comparison questions later ($0.007).
2. A first review by an LLM reviewer dropped 23, reworded 114 (questions that repeated 4 or more words of their chunk, or read stiffly) and corrected 84 answer sentences. 13 of those 14 were dropped in review: similar chunks in two policies usually hold neighbouring rules, not the same point.
3. A hand check of 10 `test2` questions dropped 3 that the first review had kept: 30%. So the first review was too lenient.
4. A strict re-check with an explicit rubric (one clear question; the chunk answers it; two-chunk questions need both chunks for one point; comparisons compare the same point). A first try with `gpt-5` stopped after 20 questions when the API credits ran out ($0.20), and showed that rubric version 1 was wrong: it judged the answer sentence alone, so it dropped items listed under "Dekkes ikke:". Rubric version 2 ran with a second LLM reviewer (gpt-6.2-sol, on a subscription plan, no API cost). On the 10 hand-checked questions it caught all 3 hand drops and dropped 2 more. Over all questions it kept 58, fixed 140 and dropped 29, mostly two-chunk questions that were two questions in one. Every fix was checked in code (answers copied exactly from their chunk, at most 200 characters, no 4-word copies); 5 failed, the reviewer repaired 3 on a second try, and 2 were dropped. The 3 hand drops stayed dropped even where the reviewer had fixed them.
5. The re-check left only 16 two-chunk and comparison questions in `test2`, so the second reviewer got 45 tasks (an anchor chunk and its 5 most similar candidate partners) and wrote 24 questions, skipping the rest as having no good question. 23 passed the code check, and a separate review pass kept 13, fixed 9 and dropped 1: 22 added (18 two-chunk, 4 comparison).

Of the 217 questions, 19 are as `gpt-5-nano` wrote them, 176 were rewritten by a reviewer and 22 were written by the second reviewer. Records: [`results/step22_questions/`](../../results/step22_questions/README.md).

## Search method on `dev2` (1,200-character chunks)

| Method | One chunk: nDCG@5 | Hit@1 | Hit@5 | Hit@10 | Two chunks: all@5 | all@10 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.637 | 0.546 | 0.709 | 0.802 | 0.385 | 0.487 |
| `vector` | **0.814** | 0.663 | 0.942 | 0.977 | **0.641** | 0.897 |
| `hybrid` (Postgres keywords) | 0.814 | 0.663 | 0.942 | 0.977 | 0.641 | 0.897 |
| `hybrid_bm25` (deployed) | 0.745 | 0.616 | 0.861 | 0.930 | 0.487 | 0.744 |

Paired against `vector` (95% bootstrap interval):

| Method | One chunk: nDCG@5 | Two chunks: all@5 |
| :--- | :--- | :--- |
| `bm25` | -0.177 (-0.276 to -0.079), worse | -0.256 (-0.410 to -0.128), worse |
| `hybrid_bm25` | -0.068 (-0.150 to +0.012), not measurable | -0.154 (-0.308 to 0.000), not measurable |
| `hybrid` (Postgres keywords) | identical on every question (see below) | identical |

- `hybrid` is in practice `vector` with a dead keyword side. Its Postgres full-text query (`plainto_tsquery`) requires every word of the question to be in the chunk, so for 213 of the 217 questions it matches no chunk at all, and RRF returns the vector order unchanged. `hybrid_bm25` is the real hybrid: BM25 scores partial word overlap, so it always contributes.
- On these questions, adding BM25 to vector search lowers the scores, though not measurably: `hybrid_bm25` is worse than `vector` on 23 single questions and better on 18. BM25 alone is measurably worse.
- This reverses the early evaluation, where `hybrid_bm25` led on the old `test` questions. Those questions often repeated the policy text; nearly all new questions were reworded so that none repeats 4 words of its chunk. That is closer to how many customers ask, but it also works against word search by construction. A likely mechanism: RRF gives both rankings equal weight, so when BM25's ranking is mostly noise its top chunks can push good vector results out of the top 5.
- Decision: `hybrid_bm25` stays deployed. It ties `vector` on reworded questions (not measurably different on either split) and measurably beat it on the old questions that use the policy's own wording, so it is the more versatile choice when real questions mix both styles. Its cost is a lower score on two-chunk questions, consistent on both splits but not measurable. The later comparisons in this step use `vector`, the leader on `dev2`, as their baseline.

## Chunk size on `dev2`

Each size was ingested into the local database only (Gemini free tier), then 1,200 was restored.

| Chunks | Count | `vector` nDCG@5 | Hit@5 | all@5 | Hit at equal text | all at equal text |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| 600 (100 overlap) | 305 | 0.773 | 0.942 | 0.538 | Hit@10 0.965 | all@10 0.692 |
| 1,200 (200) | 164 | **0.814** | 0.942 | 0.641 | Hit@5 0.942 | all@5 0.641 |
| 2,000 (300) | 98 | 0.790 | 0.930 | **0.769** | Hit@3 0.837 | all@3 0.513 |

- Against 1,200, neither size is measurably better: 600 is -0.041 (-0.110 to +0.029) on one-chunk questions, 2,000 is -0.023 (-0.099 to +0.055). 1,200 stays.
- Larger chunks help two-chunk questions (2,000: all@5 +0.128, -0.051 to +0.308, not measurable), probably because one chunk more often holds both answers. At the same amount of text sent to the generator (last two columns, not tested for significance), 2,000 scores lower.
- With `hybrid_bm25`, 600 is measurably worse than `vector` at 1,200 on both kinds.

## Chunks that follow section headings, on `dev2`

The default chunks fill up to 1,200 characters across section boundaries, so one chunk can end one section and start the next (for example "Dekkes ikke: … søl eller kondens" followed by "4.3 Bruddskade"). This variant starts a new chunk at every numbered heading ("4.2 Vann og annen væske"), joins a section under 300 characters with the next one, cuts longer sections by sentences as before, and starts each chunk with its heading path in brackets, for example "[4. Hvilke skader som erstattes > 4.2 Vann og annen væske]". The rule for keeping it was written before the runs: measurably better on one metric for one method, and measurably worse on none; only then a single `test2` run.

| Chunks | Count | Median length | `vector` nDCG@5 | `vector` all@5 | `hybrid_bm25` nDCG@5 | `hybrid_bm25` all@5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sentences, 1,200 (today) | 164 | 1,146 | 0.814 | 0.641 | 0.745 | 0.487 |
| Within sections, with heading path | 198 | 877 | 0.859 | 0.692 | 0.791 | 0.564 |
| Difference (95% interval) | | | +0.046 (-0.023 to +0.117) | +0.051 (-0.154 to +0.256) | +0.046 (-0.009 to +0.101) | +0.077 (-0.077 to +0.231) |

- All four differences point up, and none is measurable, so the rule was not met and `test2` was not run. The default chunks stay.
- The section chunks are shorter, so the top 5 carries about a quarter less text and still scores higher. At 10 chunks the picture is mixed: `vector` two-chunk all@10 drops from 0.897 to 0.795.
- Every question stayed scorable: each answer sentence is still inside one chunk.
- The heading labels are rough. The PDFs don't mark where a heading ends, so a label is the number and up to 6 words, and sometimes takes the first words of the text ("3.2 Erstatningsregler ved totalskade Selskapet avgjør om").
- This is the most promising change after the reranker, and cheap: no extra model at question time. A larger set of questions or a second variant (the heading path without the size limit, or labels taken from the PDF's font sizes) would be needed to tell whether the gain is real.

## Reranker on `dev2`

`vector_rerank` takes the top 20 `vector` results and reorders them with the `bge-reranker-v2-m3` cross-encoder of the early evaluation, on the laptop CPU.

| | `vector` | `vector_rerank` | Difference (95% interval) |
| :--- | ---: | ---: | :--- |
| One chunk: nDCG@5 | 0.814 | **0.933** | +0.119 (+0.064 to +0.179), 23 better / 4 worse: **measurably better** |
| One chunk: Hit@1 | 0.663 | 0.861 | |
| One chunk: Hit@5 | 0.942 | 0.988 | |
| Two chunks: all@5 | 0.641 | 0.667 | +0.026 (-0.154 to +0.205), 7 better / 6 worse: not measurable |
| Median search time | 11 ms | 16.2 s | |

- On one-chunk questions the reranker moves the right chunk to first place far more often (Hit@1 +0.20). In the early evaluation it was also measurable on the old reworded `dev` questions (+0.107) but not confirmed on the 25 `test` questions; `test2` below is the larger second check.
- It does not help two-chunk questions: it scores each chunk against the question on its own, so it has no reason to keep both halves of an answer in the top 5.
- The cost is 16 seconds per search on a CPU, which the phone demo cannot afford. [Making the reranker faster](#making-the-reranker-faster) halves it.

## Final check on `test2`

Run once, after the `dev2` choices were made: 55 one-chunk and 37 two-chunk or comparison questions, 1,200-character chunks.

| Method | One chunk: nDCG@5 | Hit@1 | Hit@5 | Two chunks: all@5 | all@10 | Median search |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.571 | 0.400 | 0.709 | 0.324 | 0.432 | 0.2 ms |
| `vector` | 0.748 | 0.564 | 0.891 | **0.513** | **0.784** | 11 ms |
| `hybrid` | 0.748 | 0.564 | 0.891 | 0.513 | 0.784 | 11 ms |
| `hybrid_bm25` (deployed) | 0.752 | 0.564 | 0.909 | 0.378 | 0.595 | 10 ms |
| `vector_rerank` | **0.873** | **0.764** | **0.964** | 0.486 | 0.757 | 16.4 s |

Paired differences (95% bootstrap interval):

| Comparison | One chunk: nDCG@5 | Two chunks: all@5 |
| :--- | :--- | :--- |
| `vector_rerank` against `vector` | +0.124 (+0.037 to +0.213), 20 better / 8 worse: **better** | -0.027 (-0.189 to +0.135): not measurable |
| `vector_rerank` against `hybrid_bm25` (deployed) | +0.121 (+0.045 to +0.198), 19 better / 6 worse: **better** | +0.108 (0.000 to +0.243): not measurable |
| `hybrid_bm25` against `vector` | +0.003 (-0.083 to +0.088): not measurable | -0.135 (-0.297 to +0.027): not measurable |
| `bm25` against `vector` | -0.177 (-0.312 to -0.043): **worse** | -0.189 (-0.351 to -0.027): **worse** |

- `test2` confirms the reranker: +0.12 nDCG@5 on one-chunk questions against both `vector` and the deployed `hybrid_bm25`, about the same gain as on `dev2`. It still doesn't help two-chunk questions.
- `vector` and `hybrid_bm25` tie on one-chunk questions. On two-chunk questions `hybrid_bm25` is lower on both splits (-0.135 here, -0.154 on `dev2`), never measurably.
- BM25 alone is measurably worse on both splits.
- Two-chunk questions are hard for every method: at most about half have both answers in the top 5.

## Making the reranker faster

The reranker's 16 seconds per search kept it out of the demo, so I tried to make it faster without losing its gain, at no cost and on the same laptop. The rule was fixed before the runs: a setting is kept if it is faster, its one-chunk nDCG@5 on `dev2` is at most 0.02 below the full reranker and not measurably worse, and on `test2` it is still measurably better than `vector`.

A profile on 20 question-chunk pairs showed no configuration mistake to fix. The time goes into the model itself (568 million parameters, about 310 tokens per pair). Scoring all 20 pairs in one batch and using one thread per CPU core, as before, were already the fastest settings. Cutting the input to 256 tokens saved only 4% and would cut the ends of chunks, where answers can sit, so it wasn't run. Two settings remained:

- **10 candidates instead of 20.** Fewer chunks to score. The right chunk was in the `vector` top 10 for 98% of `dev2` one-chunk questions, so little is lost.
- **A compressed copy of the model.** The same model, but with its weights stored as 8-bit integers instead of 32-bit numbers (int8 quantization, run with ONNX Runtime). It is a quarter of the size and does less arithmetic per pair.

| `dev2`, one chunk | nDCG@5 | Difference from the full reranker (95% interval) | Hit@1 | Median search | Kept? |
| :--- | ---: | :--- | ---: | ---: | :--- |
| Full reranker | 0.933 | | 0.861 | 16.2 s | |
| 10 candidates | 0.916 | -0.017 (-0.055 to +0.011): not measurable | 0.837 | 8.1 s | passes |
| Compressed model | 0.928 | -0.004 (-0.013 to 0.000): not measurable | 0.861 | 7.8 s | passes |
| Both together | 0.908 | -0.025 (-0.064 to +0.007): not measurable | 0.826 | 3.8 s | **fails** (0.025 > 0.02) |

Both settings passed alone, but together they lost 0.025, just over the limit. The difference isn't measurable, but the rule was set in advance, so the faster combination was not kept. The compressed model alone went to `test2`, run once:

| `test2`, one chunk | nDCG@5 | Hit@1 | Median search | Against the full reranker | Against `vector` |
| :--- | ---: | ---: | ---: | :--- | :--- |
| Full reranker | 0.873 | 0.764 | 16.4 s | | +0.124: **better** |
| Compressed model | 0.871 | 0.764 | 7.9 s | -0.002 (-0.024 to +0.018): not measurable | +0.122 (+0.037 to +0.208), 20 better / 7 worse: **better** |

- The compressed model keeps the reranker's gain at half the time: 8 seconds instead of 16. On two-chunk questions nothing changed measurably, on either split.
- 8 seconds is still far too slow for a chat demo that searches in 11 ms, so the demo is unchanged. The remaining options cost money: a GPU (about 0.1 s) or a hosted reranker (about 0.2 to 0.5 s). Both are untested here.
- The compressed model is made once from the pinned model by `python -m src.retrieval.export_onnx_reranker`, and each run records its file hash. The usual conversion tool doesn't support the pinned `transformers` version, so the script converts the model directly.

## Why two-chunk questions score lower

A two-chunk question needs two places in the policy: usually the main rule, and a limit, exception or deductible printed elsewhere. Examples from `test2`, with `vector` search:

| Question | Chunks needed | Both in top 5? |
| :--- | :--- | :--- |
| `t116` "Hva må jeg betale i egenandel hvis en vindusrute knuser i leiligheten jeg leier?" | Glass-breakage cover (page 3) and the deductible table "Bruddskade på bygningsglass ... 2 000" (page 6) | No, top 10 yes |
| `t128` "Kan jeg bruke uhellsdekningen hvis møblene mine får skader av kondens?" | "Dekkes ikke: ... kondens" and the cross-reference "Unntakene ... i punkt 4.1-4.9 gjelder også" | Yes |
| `t123` (comparison) "Hvor stor prosentandel må jeg betale selv utover den faste egenandelen for rettshjelp med Topp og Standard innbo?" | Topp: "20 prosent av utgifter" in running text; Standard: the table row "4 000 pluss 20 % av overskytende" | No, not in top 10 either |

| `vector` on `test2` | Top 5 | Top 10 |
| :--- | ---: | ---: |
| One chunk (Hit) | 0.891 | 0.927 |
| Two chunks, same policy (all) | 0.467 | 0.767 |
| Comparison (all) | 0.714 | 0.857 |

- The second chunk rarely resembles the question. Search ranks by similarity to the question; the main rule matches, but a deductible table, a cross-reference or a general calculation rule shares little meaning with it, so it lands below rank 5. Of the 16 two-chunk misses, 9 have both chunks in the top 10.
- The test is stricter: both chunks must be in the top k.
- Some questions are long scenarios with several conditions, which one question vector has to cover at once.
- Comparisons do better because the two policies often use the same wording; they fail when one policy puts the point in a table.
- The reranker doesn't help (all@5 0.486 against 0.513): it scores each chunk against the question on its own.

In the demo, the generator gets the top 5 chunks, so for about half of such questions it would miss part of the answer, usually the amount or the exception.

## What the better questions changed

| Question | Early evaluation (25 test questions) | New questions (`dev2` 125, `test2` 92) |
| :--- | :--- | :--- |
| Does the reranker help? | Measurable on reworded `dev` (+0.107), not confirmed on `test` (+0.045). Not deployed. | Yes for one-chunk questions: +0.12 nDCG@5, measurable on both `dev2` and `test2`. No for two-chunk questions. |
| Does BM25 help vector search? | Yes: `hybrid_bm25` measurably beat `vector` on `test` (+0.140, original wording). | No: tied on one-chunk questions, lower (not measurably) on two-chunk questions. |
| Is BM25 alone enough? | Close to the best on wording that copies the policy. | Measurably worse than `vector` on both splits. |
| Does chunk size matter? | Not tested. | 600, 1,200 and 2,000 characters: no measurable difference. |
| Do chunks that follow the section headings help? | Not tested. | Higher on all four comparisons (+0.05 to +0.08), none measurable. Not deployed. |
| Smallest measurable difference | About 0.1 to 0.15 (25 questions) | Observed intervals about ±0.08 on one-chunk questions; still about ±0.15 on two-chunk ones. |

Why the results moved:

- The old questions often repeated words of the policy text, which favours word search; the new ones were rewritten so that none repeats 4 words of its chunk. The BM25 advantage in the early evaluation probably came largely from that; the old questions themselves were not re-run.
- Larger sets narrow the intervals enough to see a 0.12 gain twice. With 25 questions the same gain could not be told from noise.
- The two-chunk questions show a weakness that single-chunk questions hid: no method finds both halves of an answer reliably, and the reranker doesn't fix it.

What this means for the demo:

- The deployed `hybrid_bm25` stays. It is not better than plain `vector` on the new questions, but it keeps the gain on questions that use the policy's own words. Weighting BM25 lower in the fusion might remove its two-chunk cost; that is not tested.
- `hybrid` should not be chosen over `vector`: on these questions it is the same search with an extra query that returns nothing.
- The reranker is the one measurable gain, but at 16 seconds per search on a CPU it would need a GPU or a hosted reranker. Its effect on the final answers is not measured; that is answer evaluation, not this step.

## Known flaws

- An LLM wrote or rewrote every question, and reviewers made most of them avoid 4-word copies from their chunk. That favours meaning-based search over word search; real customer questions may sit in between.
- The LLM reviewers that fixed questions also judged them. The only independent check is the hand check of 10, which was done before the second reviewer's fixes.
- Some two-chunk questions are contrived: long scenarios with three conditions (for example `t110`, `t112`, `t125`) read more like exam questions than what a customer would ask.
- 7 comparison questions in `test2`. Comparisons are reported together with two-chunk questions.
- One embedding model and one reranker. Two ways of cutting chunks (sentences, and sentences within sections), each tried once. Overlap was scaled with size, not tested separately.

## Cost

About $0.32 in API calls: $0.12 for `gpt-5-nano` question generation and $0.20 for the stopped `gpt-5` re-check. Embeddings used the Gemini free tier, the second reviewer ran on a subscription plan, and the reranker ran on the CPU. The faster-reranker runs cost nothing: about one hour of laptop CPU.
