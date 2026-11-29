# Retrieval steps: details

This report holds the details of each chunk change and of the reranker in the [retrieval improvement plan](../plan.md): what changed, chunk counts and nDCG@5 before and after. For the summary of all steps, see [Score history](../../README.md#score-history) in the README.

All numbers are scorer version 2 on the 53 `dev` questions. A difference is measurable only if its 95% bootstrap interval excludes 0.

## Table-aware extraction (step 2a)

The policies list what is covered and what isn't in two-column tables (`Omfattes` / `Omfattes ikke`). PyMuPDF's `get_text()` wrote the right column into the middle of the left one, so a chunk couldn't tell covered from excluded items. Step 2a writes all 118 tables as `Omfattes: ... Omfattes ikke: ...` ([spec](../specs/step2a-table-extraction.md)). The chunking didn't change: still 209 chunks.

The following table shows nDCG@5 on 53 `dev` questions, before and after:

| Method | Original wording | Reworded wording |
| :--- | :--- | :--- |
| `vector` | 0.726 to 0.699 | 0.662 to 0.622 |
| `hybrid` | 0.737 to 0.710 | 0.662 to 0.622 |
| `bm25` | 0.830 to 0.822 | 0.686 to 0.696 |
| `hybrid_bm25` | 0.842 to 0.820 | 0.728 to 0.697 |

None of the 8 differences is measurable: every 95% interval includes 0. Retrieval scoring can't show the gain, because the answer sentence was in the chunk before too, only next to items from the other column. The gain should show in the answers, which step 6 measures.

## Sentence chunking (step 2b)

Before this step, 136 of 209 chunks were cut at exactly 1,200 characters, often mid-word, and 21 were page tails under 300 characters. Step 2b joins the pages of each PDF and cuts them at sentence ends ([spec](../specs/step2b-sentence-chunking.md)). The size limit stays 1,200 characters.

| Measure | Before | After |
| :--- | ---: | ---: |
| Chunks | 209 | 183 |
| Median size | 1,200 characters | 1,145 characters |
| Smallest chunk | 18 characters | 310 characters |
| Chunks under 300 characters | 21 | 0 |

The following table shows nDCG@5 on 53 `dev` questions, before and after:

| Method | Original wording | Reworded wording |
| :--- | :--- | :--- |
| `vector` | 0.699 to 0.713 | 0.622 to 0.650 |
| `hybrid` | 0.710 to 0.713 | 0.622 to 0.650 |
| `bm25` | 0.822 to 0.827 | 0.696 to 0.715 |
| `hybrid_bm25` | 0.820 to 0.821 | 0.697 to 0.715 |

None of the 8 differences is measurable: every 95% interval includes 0. The widest is `vector` on the reworded wording: 16 questions better, 14 worse, +0.029 (95% interval -0.100 to +0.154).

- Missing answers: none. All 78 answer sentences are in the new chunks, checked before scoring (`python -m src.evals.retrieval_eval answers`).
- The questions were written from the old chunks. `source_text` now reads them from a saved snapshot, so `check` and the reworded-question test still work.
- Chunks are fuller on average, so a part of any gain could come from size, not from the cut points. No gain is measurable anyway.
- The new chunks are cleaner for the reader and for the answer step, which step 6 measures.

## Identical chunks stored once (step 3)

Before this step, 183 rows held 166 different texts. The two car policies, the two home contents policies and a car and a home policy shared 16 texts word for word, and 2 more pairs differed only in the list mark (`•` or `·`). Step 3 stores each text once, with every place it comes from in a `sources` column ([spec](../specs/step3-duplicate-chunks.md)). The row keeps `doc_name` and `page_number` of the first source, in the order the PDFs are read. Search results and the `/ask` response list all sources.

| Measure | Before | After |
| :--- | ---: | ---: |
| Rows | 183 | 164 |
| Rows with more than one source | 0 | 17 |

The ingest reused the stored vectors, so the step made no embedding call.

In the step 2b runs, a copy of an already retrieved text sat in the top 5 for 14 to 22 of the 53 `dev` questions, depending on method and wording (16 for `vector` on the original wording). Each copy took a place that another chunk could have had. The first correct rank changed for 5 to 9 questions per run.

The following table shows nDCG@5 on 53 `dev` questions, before and after:

| Method | Original wording | Reworded wording |
| :--- | :--- | :--- |
| `vector` | 0.713 to 0.723 | 0.650 to 0.660 |
| `hybrid` | 0.713 to 0.723 | 0.650 to 0.660 |
| `bm25` | 0.827 to 0.836 | 0.715 to 0.714 |
| `hybrid_bm25` | 0.821 to 0.829 | 0.715 to 0.722 |

None of the 8 differences is measurable: every 95% interval includes 0. The widest is `vector` on both wordings: 2 questions better, none worse, +0.010 (95% interval 0.000 to +0.027). The scorer counts only the first correct chunk, so removing a copy can't lower a score by itself.

- Missing answers: none. All 78 answer sentences are in the new chunks, checked before scoring.
- Near-copies stay: the same paragraph cut at different points in two policies. 41 pairs share at least half their 5-word runs, and 4 share 90% or more. Merging them would lose text. MMR or a reranker (step 5) can handle them later.

Known flaw: a question about one policy can now be answered from a row whose first source is another policy. The text is the same and `sources` lists both, but the retrieval scorer doesn't check sources. Step 6 checks that an answer cites the question's policy.

## Reranker (step 5)

The `hybrid_bm25` top 20 is reordered by the cross-encoder `BAAI/bge-reranker-v2-m3` (revision `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`), with inputs cut at 512 tokens ([spec](../specs/step5-reranker.md)). Ties keep the `hybrid_bm25` order. It runs locally on an 8-core CPU with no GPU, using `sentence-transformers` 6.3.0 and `torch` 2.14.1+cpu from `requirements-rerank.txt`. CI doesn't install that file: the tests use a fake scorer.

The following table shows the metrics on 53 `dev` questions on the step 3 chunks, before and after:

| Metric | Original wording | Reworded wording |
| :--- | :--- | :--- |
| nDCG@5 | 0.829 to 0.884 | 0.722 to 0.829 |
| Hit@1 | 0.755 to 0.774 | 0.642 to 0.679 |
| Hit@5 | 0.887 to 0.981 | 0.793 to 0.943 |
| MRR@20 | 0.821 to 0.854 | 0.720 to 0.795 |
| Hit@20 | 1.000 to 1.000 | 0.981 to 0.981 |

- Reworded wording: 12 questions better, 3 worse, nDCG@5 +0.107 (95% interval +0.029 to +0.189). This is a measurable gain.
- Original wording: 8 better, 5 worse, +0.055 (95% interval -0.014 to +0.131). No measurable difference. The copied words already help BM25 on this wording, so there is less to gain.
- Most of the gain is in the top 5: Hit@5 rises by 0.09 to 0.15, Hit@1 only by 0.02 to 0.04.

The following table shows the search time per question:

| Method | Wording | Median | 95th percentile |
| :--- | :--- | ---: | ---: |
| `hybrid_bm25` | Original | 9.9 ms | 13.8 ms |
| `hybrid_bm25` | Reworded | 9.8 ms | 10.8 ms |
| `hybrid_bm25_rerank` | Original | 20,472 ms | 24,853 ms |
| `hybrid_bm25_rerank` | Reworded | 17,882 ms | 20,057 ms |

Known flaws:

- About 20 seconds per question on this CPU is too slow for the API. A GPU or a smaller reranker would be needed.
- Only nDCG@5 has a bootstrap interval. The other metrics have none.
- The model takes 2.2 GB of disk in the Hugging Face cache, and `torch` about 0.75 GB in the virtual environment.
- With 53 questions, only large differences are measurable.
