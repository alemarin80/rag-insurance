# Retrieval experiments

This report explains how I compared search methods, what changed at each step, and which results held up on questions I saved for testing. Start with the [score history](#score-history) or the [final comparison](#final-scores-on-the-test-questions). See the [retrieval improvement plan](../plan.md) for the order of work and the [evaluation spec](../specs/step00-retrieval-eval.md) for how the question set was built.

All numbers are scorer version 2 on the 53 `dev` questions. A difference is measurable only if its 95% bootstrap interval excludes 0.

## BM25 word search (step 1)

`bm25` is BM25 word search over the chunk text, using `bm25s` with a Norwegian stemmer, kept in memory ([spec](../specs/step01-bm25.md)). It replaces nothing: it is a new search method, scored on the starting chunks (209).

| Wording | `vector` | `bm25` | Difference (95% interval) |
| :--- | ---: | ---: | :--- |
| Original | 0.726 | 0.830 | +0.104 (-0.008 to +0.213), not measurable |
| Reworded | 0.662 | 0.686 | +0.024 (-0.106 to +0.154), not measurable |

The copied words in the original questions favor `bm25`. On the reworded wording the two are level, but they miss different questions: 11 each in the top 5, only 4 the same. That is the case for combining them in step 4. See [Search methods compared](#search-methods-compared-starting-chunks) for the full tables.

## Table-aware extraction (step 2a)

Step 2a fixed a bug: it changes what the chunks say, not how search works. It is scored to check that the fix did no harm; the scorer can't see its gain (see below). The README score history therefore shows steps 2a and 2b as one row.

The policies list what is covered and what isn't in two-column tables (`Omfattes` / `Omfattes ikke`). PyMuPDF's `get_text()` wrote the right column into the middle of the left one, so a chunk couldn't tell covered from excluded items. Step 2a writes all 118 tables as `Omfattes: ... Omfattes ikke: ...` ([spec](../specs/step02a-table-extraction.md)). The chunking didn't change: still 209 chunks.

The following table shows nDCG@5 on 53 `dev` questions, before and after:

| Method | Original wording | Reworded wording |
| :--- | :--- | :--- |
| `vector` | 0.726 to 0.699 | 0.662 to 0.622 |
| `hybrid` | 0.737 to 0.710 | 0.662 to 0.622 |
| `bm25` | 0.830 to 0.822 | 0.686 to 0.696 |
| `hybrid_bm25` | 0.842 to 0.820 | 0.728 to 0.697 |

None of the 8 differences is measurable: every 95% interval includes 0. Retrieval scoring can't show the gain, because the answer sentence was in the chunk before too, only next to items from the other column. The gain should show in the answers, which step 6 measures.

## Sentence chunking (step 2b)

Before this step, 136 of 209 chunks were cut at exactly 1,200 characters, often mid-word, and 21 were page tails under 300 characters. Step 2b joins the pages of each PDF and cuts them at sentence ends ([spec](../specs/step02b-sentence-chunking.md)). The size limit stays 1,200 characters.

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

Before this step, 183 rows held 166 different texts. The two car policies, the two home contents policies and a car and a home policy shared 16 texts word for word, and 2 more pairs differed only in the list mark (`•` or `·`). Step 3 stores each text once, with every place it comes from in a `sources` column ([spec](../specs/step03-duplicate-chunks.md)). The row keeps `doc_name` and `page_number` of the first source, in the order the PDFs are read. Search results and the `/ask` response list all sources.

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

## Hybrid with BM25 (step 4)

`hybrid_bm25` merges the `vector` and `bm25` rankings with Reciprocal Rank Fusion, as `hybrid` does with PostgreSQL keyword search ([spec](../specs/step04-hybrid-bm25.md)). Scored on the starting chunks, against `hybrid`:

| Wording | `hybrid` | `hybrid_bm25` | Better / worse questions | Difference (95% interval) |
| :--- | ---: | ---: | :--- | :--- |
| Original | 0.737 | 0.842 | 13 / 2 | +0.105 (+0.036 to +0.178), measurable |
| Reworded | 0.662 | 0.728 | 14 / 5 | +0.067 (-0.021 to +0.156), not measurable |

It is the first measurable gain, and the `test` questions confirm it on the original wording (+0.125). Fusion found fewer extra answers than the different misses promised: it still misses 9 reworded questions in the top 5, against 11 for each side alone. It is the API default (plan step 12). See [Search methods compared](#search-methods-compared-starting-chunks) for the full tables.

## Reranker (step 5)

The `hybrid_bm25` top 20 is reordered by a cross-encoder, with inputs cut at 512 tokens. Two models run, both in float32: `BAAI/bge-reranker-v2-m3` (`hybrid_bm25_rerank`, revision `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`, 2.2 GB on disk) and `Alibaba-NLP/gte-multilingual-reranker-base` (`hybrid_bm25_rerank_gte`, revision `9ba3cad4568fc0c9299265c963d1eb11df23840d`, 600 MB on disk, loaded without `trust_remote_code`) ([spec](../specs/step05-reranker.md)). Ties keep the `hybrid_bm25` order. It runs locally on an 8-core CPU with no GPU, using `sentence-transformers` 6.3.0 and `torch` 2.14.1+cpu from `requirements-rerank.txt`. CI doesn't install that file: the tests use a fake scorer.

The following table shows the metrics on 53 `dev` questions on the step 3 chunks, before and after:

| Metric | Original: `hybrid_bm25` | bge | gte | Reworded: `hybrid_bm25` | bge | gte |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| nDCG@5 | 0.829 | 0.884 | 0.828 | 0.722 | 0.829 | 0.752 |
| Hit@1 | 0.755 | 0.774 | 0.698 | 0.642 | 0.679 | 0.566 |
| Hit@5 | 0.887 | 0.981 | 0.943 | 0.793 | 0.943 | 0.906 |
| MRR@20 | 0.821 | 0.854 | 0.798 | 0.720 | 0.795 | 0.710 |
| Hit@20 | 1.000 | 1.000 | 1.000 | 0.981 | 0.981 | 0.981 |

- Reworded wording: 12 questions better, 3 worse, nDCG@5 +0.107 (95% interval +0.029 to +0.189). This is a measurable gain.
- Original wording: 8 better, 5 worse, +0.055 (95% interval -0.014 to +0.131). No measurable difference. The copied words already help BM25 on this wording, so there is less to gain.
- Most of the bge gain is in the top 5: Hit@5 rises by 0.09 to 0.15, Hit@1 only by 0.02 to 0.04.
- gte against `hybrid_bm25`, reworded wording: 13 better, 14 worse, nDCG@5 +0.030 (95% interval -0.076 to +0.139). No measurable difference. Original wording: 9 better, 13 worse, 0.000 (-0.099 to +0.104). No measurable difference.
- gte against bge, reworded wording: 7 better, 17 worse, -0.077 (95% interval -0.151 to -0.004). bge is measurably better. Original wording: 6 better, 12 worse, -0.055 (-0.126 to +0.015). No measurable difference.
- gte Hit@1 is below `hybrid_bm25` on both wordings. It raises Hit@5 by 0.05 to 0.11, less than bge does.

The following table shows the search time per question:

| Method | Wording | Median | 95th percentile |
| :--- | :--- | ---: | ---: |
| `hybrid_bm25` | Original | 9.9 ms | 13.8 ms |
| `hybrid_bm25` | Reworded | 9.8 ms | 10.8 ms |
| `hybrid_bm25_rerank` | Original | 20,472 ms | 24,853 ms |
| `hybrid_bm25_rerank` | Reworded | 17,882 ms | 20,057 ms |
| `hybrid_bm25_rerank_gte` | Original | 6,935 ms | 16,284 ms |
| `hybrid_bm25_rerank_gte` | Reworded | 7,153 ms | 8,731 ms |

Known flaws:

- About 20 seconds per question for bge on this CPU is too slow for the API. gte takes about 7 seconds and loses the gain. The 95th percentile of gte on the original wording (16 seconds) comes from a few questions that took 14 to 20 seconds. The cause is unknown.
- Only nDCG@5 has a bootstrap interval. The other metrics have none.
- The models take 2.2 GB (bge) and 600 MB (gte) of disk in the Hugging Face cache, and `torch` about 0.75 GB in the virtual environment.
- With 53 questions, only large differences are measurable.

## Retrieval improvement

The goal is the process: change one thing, measure it, and write down what the measurement can't tell. Evaluation flaws are fixed in a new scorer version, and numbers are compared only within one version. The `test` questions stay unscored until the final comparison. For the order of work, see the [plan](../plan.md).

### Search methods

The project has two different word searches. BM25 doesn't use the PostgreSQL keyword search.

| Method | How it searches | Used in |
| :--- | :--- | :--- |
| `vector` | By meaning: cosine similarity of the question and chunk embeddings | `--mode vector`, `/ask` with `"mode": "vector"` |
| `hybrid` | `vector` plus PostgreSQL keyword search (`plainto_tsquery`), merged with RRF. A chunk matches the keyword side only if it contains every word of the question, after stemming and without stop words | `--mode hybrid`, `run_eval` |
| `bm25` | BM25 in memory (`src/retrieval/bm25.py`). Every chunk gets a score for each question word it contains, weighted by how rare the word is | `--mode bm25` only |
| `hybrid_bm25` | `vector` plus `bm25`, merged with RRF: the top 30 chunks of each side, scored `1 / (60 + rank)` per side | `--mode hybrid_bm25`, the API default, the answer evaluation |
| `hybrid_bm25_rerank` | The `hybrid_bm25` top 20, reordered by the cross-encoder `BAAI/bge-reranker-v2-m3`, which reads the question and each chunk together | `--mode hybrid_bm25_rerank` only |
| `hybrid_bm25_rerank_gte` | The same, with the lighter cross-encoder `Alibaba-NLP/gte-multilingual-reranker-base` (600 MB, against 2.2 GB) | `--mode hybrid_bm25_rerank_gte` only |

The PostgreSQL keyword search matches almost nothing: 2 of the 53 `dev` questions in the original wording, and 1 in the reworded wording. `hybrid` is therefore close to `vector` alone. It stays as the baseline for `hybrid_bm25` (step 4), which uses BM25 instead.

For example, `q043` asks `Hva er erstatningen for tyveri av sykkel registrert i FG-godkjent sykkelregister?`. Every word is in the chunk, so the keyword search matches. Its reworded version, `Hvor mye får jeg hvis sykkelen min blir stjålet og den står i et godkjent sykkelregister?`, contains words that the chunk doesn't, so the keyword search finds nothing. BM25 still scores the chunk on `sykkel` and `sykkelregister`.

### How scoring works

Each question stores an answer sentence copied from the policy text. A retrieved chunk is correct if it contains that sentence, whichever document it comes from, so the labels survive re-chunking (scorer version 2, see the [spec](../specs/step00-retrieval-eval.md)). For each question, the scorer takes the rank of the first correct chunk in the top 20:

- **Hit@k:** 1 if a correct chunk is in the top k (1, 5 or 20), else 0.
- **MRR@20:** 1 divided by the rank of the first correct chunk, or 0 if none is in the top 20.
- **nDCG@5:** 1 divided by log2(rank + 1) if the first correct chunk is in the top 5, else 0. Rank 1 scores 1.0, rank 2 scores 0.63 and rank 5 scores 0.39. It's the main measure.

Each metric is the mean over the questions. To compare two runs, the scorer takes the per-question difference in nDCG@5 and draws 10,000 bootstrap samples of it. A difference is measurable only if the 95% interval excludes 0.

There are 78 questions: 53 `dev` questions for tuning and 25 `test` questions, kept unscored until the final comparison.

Many questions repeat the policy text word for word, which flatters word search. Each question that repeats 4 or more words in a row from its source chunk also has a reworded version, with the same answer sentence: 23 of the 53 `dev` questions. "Original" uses the questions as generated, "reworded" uses the reworded version where one exists.

### Score history

Each step changes one thing. The following tables show nDCG@5 for each search method after each step, on the 53 `dev` questions with scorer version 2. Steps 1 and 4 add a search method (a new column), and steps 2a, 2b and 3 change the chunks (a new row). Steps 2a and 2b share one row, "chunk cleanup": 2a fixed a bug in how the PDF tables were read, a fix that search scoring can't reward, so its own score says little. For each step apart, with chunk counts, sizes and every metric, see the [step details](retrieval-steps.md).

Reworded wording (the harder questions, and the baseline for later steps):

| After step | Change | Chunks | `vector` | `hybrid` | `bm25` | `hybrid_bm25` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 0, 1, 4 | Starting chunks; `bm25` (step 1) and `hybrid_bm25` (step 4) added | 209 | 0.662 | 0.662 | 0.686 | 0.728 |
| 2a, 2b | Chunk cleanup: tables read column by column, chunks cut at sentence ends | 183 | 0.650 | 0.650 | 0.715 | 0.715 |
| 3 | Identical chunks stored once | 164 | 0.660 | 0.660 | 0.714 | 0.722 |

Original wording (questions that often copy the policy text, which favors word search):

| After step | Change | Chunks | `vector` | `hybrid` | `bm25` | `hybrid_bm25` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 0, 1, 4 | Starting chunks; `bm25` (step 1) and `hybrid_bm25` (step 4) added | 209 | 0.726 | 0.737 | 0.830 | 0.842 |
| 2a, 2b | Chunk cleanup: tables read column by column, chunks cut at sentence ends | 183 | 0.713 | 0.713 | 0.827 | 0.821 |
| 3 | Identical chunks stored once | 164 | 0.723 | 0.723 | 0.836 | 0.829 |

Step 5 adds a reranker on top of `hybrid_bm25`, on the step 3 chunks ([spec](../specs/step05-reranker.md)). It only reorders the top 20, so Hit@20 can't change:

| Wording | `hybrid_bm25` | Reranker | nDCG@5 | Difference vs `hybrid_bm25` (95% interval) | Verdict |
| :--- | ---: | :--- | ---: | :--- | :--- |
| Reworded | 0.722 | `hybrid_bm25_rerank` (bge) | 0.829 | +0.107 (+0.029 to +0.189) | Measurable gain |
| Reworded | 0.722 | `hybrid_bm25_rerank_gte` | 0.752 | +0.030 (-0.076 to +0.139) | No measurable difference |
| Original | 0.829 | `hybrid_bm25_rerank` (bge) | 0.884 | +0.055 (-0.014 to +0.131) | No measurable difference |
| Original | 0.829 | `hybrid_bm25_rerank_gte` | 0.828 | 0.000 (-0.099 to +0.104) | No measurable difference |

Both models run in float32 on the CPU. The lighter model, `hybrid_bm25_rerank_gte`, was added to cut the time per question.

What the history shows:

- The choice of search method matters most. On `dev`, the reranker is the largest gain, and the only one measurable on the reworded wording. The `test` questions don't confirm it (see [Final scores](#final-scores-on-the-test-questions)). `hybrid_bm25` against `hybrid` is measurable on the original wording: +0.105 (95% interval +0.036 to +0.178). On the reworded wording it's +0.067, which isn't measurable.
- The lighter reranker keeps none of the gain. Against bge it is -0.077 on the reworded wording (95% interval -0.151 to -0.004, measurably worse) and -0.055 on the original (-0.126 to +0.015, no measurable difference). It takes a median of about 7 seconds per question, against 18 to 20 seconds for bge, and is still far slower than the 20 ms without a reranker.
- The chunk changes (steps 2a, 2b and 3) leave the scores about where they started. From the starting chunks to step 3, no method changed measurably on either wording. The mean change is between -0.014 and +0.028.
- Under the flat means, single questions move both ways. For example, `vector` on the reworded wording got better on 12 questions and worse on 16 from the starting chunks to step 3.
- Retrieval scoring can't show what the chunk changes were for. Tables that keep covered and excluded items apart, and chunks that end at sentence ends, should help the answers. Step 6 scores answers only on the final chunks, so it can't show that gain either.
- With 53 questions, a mean nDCG@5 difference must be about 0.07 to 0.1 to be measurable.

### Chunk contexts (step 7)

Step 7 ([spec](../specs/step07-contextual-retrieval.md)) gave each chunk 1 to 2 Norwegian sentences, written by `gpt-5-mini` from the whole policy, that say which policy, section and point the chunk belongs to. Search embedded and indexed the context plus the chunk text. The stored chunk text, the scorer and the generator didn't change. The result is no measurable difference, so the search tables are back to the chunk text alone. The contexts stay in `data/chunk_contexts.jsonl`, and `python -m src.ingestion.ingest --contexts` uses them again.

The following table shows nDCG@5 on the 53 `dev` questions, against step 3:

| Method | Wording | Step 3 | With contexts | Difference (95% interval) |
| :--- | :--- | ---: | ---: | :--- |
| `vector` | original | 0.723 | 0.691 | -0.032 (-0.092 to +0.028) |
| `vector` | reworded | 0.660 | 0.654 | -0.006 (-0.075 to +0.066) |
| `bm25` | original | 0.836 | 0.822 | -0.014 (-0.036 to +0.002) |
| `bm25` | reworded | 0.714 | 0.712 | -0.002 (-0.037 to +0.035) |
| `hybrid_bm25` | original | 0.829 | 0.810 | -0.018 (-0.077 to +0.039) |
| `hybrid_bm25` | reworded | 0.722 | 0.721 | -0.001 (-0.054 to +0.050) |

What the runs show:

- The context helps when a question names a point. `q046` asks what point 5.3 says, and the right chunk rose from rank 14 to 3 in `hybrid_bm25`.
- It hurts questions about legal aid. All five PDFs contain the same legal-aid terms (*Rettshjelp*), and 43 contexts begin with "Fra vilkårene for Rettshjelp, punkt ...". A question with the word *rettshjelp* lifts all of those chunks, and the right one sinks. 7 of the 11 questions that got worse in `hybrid_bm25` ask about legal aid, for example `q029` (rank 1 to 5) and `q091` (19 to not found).
- The file name doesn't help either. In a BM25 test, the file name in front of each chunk changed nDCG@5 by -0.007 (original) and -0.008 (reworded): no question names a file.
- The contexts say where a chunk sits, not what it says. A context that names the rule, amount or exception is untested.

The first pass used `gpt-5-nano`, and 62 of its 164 contexts were in English or described the task ("The user asks for ..."). The prompt now asks for the context alone, in Norwegian. A 10-chunk test of three versions picked `gpt-5-mini` at low effort: `gpt-5-nano` at medium effort wrote vaguer contexts at twice the cost.

Ten contexts, drawn with seed 42:

| File | Context |
| :--- | :--- |
| `fremtind_reise.pdf` | Fra vilkårene for Rettshjelp (Vilkårs id: FFE-003.001-001 av 01.08.2020), punkt 6 Egenandel under Rettshjelp; utdraget gir regler for egenandel. |
| `fremtind_bil_kasko.pdf` | Fra vilkårene for Minikaskoforsikring, punkt 3.3 Erstatningsregler ved reparasjon under 3. Erstatningsberegning; utdraget gir regler for reparasjonsoppgjør og 8 års reparasjonsgaranti for privatbil. |
| `fremtind_bil_ansvar.pdf` | Fra vilkårene for Fører- og passasjerulykkesforsikring, punkt 3.2 Livsvarig medisinsk invaliditet under 3. Definisjoner og punkt 4 Forsett/uaktsom fremkalling av forsikringstilfellet; utdraget gir regler for vurdering av livsvarig medisinsk invaliditet og for ansvar ved forsett eller grov uaktsomhet. |
| `fremtind_innbo_standard.pdf` | Fra vilkårene for Rettshjelp, punkt 5.1 Erstatningsberegning under 5. Erstatningsregler og plikter i skadeoppgjøret; utdraget gir regler for erstatningsberegning og fordeling av rettshjelpsutgifter ved tvist. |
| `fremtind_innbo_standard.pdf` | Fra vilkårene for Ansvar, punkt 4.1 Sikredes plikter ved skadetilfelle under Ansvar; utdraget gir regler for sikredes plikter ved erstatningskrav. |
| `fremtind_innbo_standard.pdf` | Fra vilkårene for Standard innboforsikring (PBK-210.100-014), punkt 6.1 Ved montert skadeforebyggende tiltak under 6. Egenandel; utdraget gir regler for reduksjon/bortfall av egenandel og avskrivningsregler for gjenstander, samt innledende bestemmelser knyttet til punkt 7 Yrkesskade. |
| `fremtind_bil_kasko.pdf` | Fra vilkårene for rettshjelp, punkt 1 Hvem forsikringen gjelder for under Rettshjelp-vilkåret; utdraget gir regler for hvem, hvor og når forsikringen gjelder. |
| `fremtind_bil_kasko.pdf` | Fra vilkårene for Minikaskoforsikring, punkt 2.4.2 Transport av kjøretøy under 2.4 Veihjelp; utdraget lister opp hva som dekkes for assistanse ved upåregnelig driftsstans, tom drivstofftank, feilfylling og merutgifter ved henting/transport, samt en begrensning i erstatningen. |
| `fremtind_reise.pdf` | Fra vilkårene for Reiseforsikring, punkt 10.7 Erstatningsregler for sykdom på reise under 10. Hva forsikringen omfatter ved sykdom på reisen; utdraget gir regler for dokumentasjonsplikt, forhåndsgodkjennelse og behandlingstid/hjemtransport. |
| `fremtind_bil_kasko.pdf` | Fra vilkårene for Minikaskoforsikring (Vilkårs id: PMO-357.210-013), punkt 1.3 Personlige eiendeler og punkt 2 «Hvilke skader blir erstattet» under del 1–2; utdraget lister opp hva som dekkes og hva som ikke dekkes for personlige eiendeler i bobil samt brann, tyveri/hærverk, glass og veihjelp. |

Cost: $0.65 for the 164 `gpt-5-mini` contexts (input billed in full; the provider's prompt cache may have cut it), $0.07 for the 10-chunk test and $0.13 for the discarded `gpt-5-nano` pass. The 164 chunk embeddings used the Gemini free tier.

Known flaws:

- In 10 spot checks against the chunk text, 9 contexts named the right section and point, and 1 named a point that is only partly in the chunk. The other 154 aren't checked.
- 74 of 164 contexts don't name the policy of their file, because the chunk sits in shared terms such as legal aid. The prompt doesn't pass the file name.
- The answer evaluation (step 6) didn't run on the contexts, since retrieval showed no gain.

### Final scores on the test questions

The 25 `test` questions were scored once, at the end, with every method and both wordings. No setting was tuned on them. 12 of the 25 have a reworded version; the other 13 use the original wording in both columns.

| Method | `dev` original | `test` original | `dev` reworded | `test` reworded |
| :--- | ---: | ---: | ---: | ---: |
| `vector` | 0.723 | 0.836 | 0.660 | 0.752 |
| `hybrid` | 0.723 | 0.851 | 0.660 | 0.752 |
| `bm25` | 0.836 | 0.956 | 0.714 | 0.793 |
| `hybrid_bm25` | 0.829 | **0.976** | 0.722 | 0.871 |
| `hybrid_bm25_rerank` | **0.884** | 0.956 | **0.829** | **0.916** |

nDCG@5, scorer version 2, the 164 chunks of step 3 without contexts. Paired differences on `test` (95% interval):

| Comparison | Original | Reworded |
| :--- | :--- | :--- |
| `hybrid_bm25` against `hybrid` | +0.125 (+0.035 to +0.230), measurable | +0.119 (-0.005 to +0.245) |
| `hybrid_bm25` against `vector` | +0.140 (+0.050 to +0.246), measurable | +0.119 (-0.005 to +0.245) |
| `hybrid_bm25` against `bm25` | +0.020 (-0.054 to +0.089) | +0.078 (-0.014 to +0.170) |
| `hybrid_bm25_rerank` against `hybrid_bm25` | -0.020 (-0.069 to +0.020) | +0.045 (-0.044 to +0.154) |

- `test` confirms step 4: `hybrid_bm25` beats `hybrid` and `vector` measurably on the original wording, and leads on the reworded one. It is also ahead of `bm25` alone on both wordings, but not measurably.
- `test` doesn't confirm step 5. On `dev` the reranker gained +0.107 on the reworded wording. On `test` it gains +0.045, not measurable, and loses 0.020 on the original wording. With 25 questions only a difference of about 0.1 to 0.15 is measurable, so this doesn't show that the reranker doesn't help.
- `test` scores are higher than `dev` for every method. The 25 questions seem easier; it isn't a sign of tuning, since every method gains.
- The reranker showed no measurable gain on `test`, so the API uses `hybrid_bm25` without it. It was also slow: in this CPU benchmark, median retrieval time was about 30 seconds per question with the BGE reranker and about 20 ms without it, excluding embedding the question and generating the answer. That is in line with a large cross-encoder scoring 20 chunks of up to 512 tokens in float32 on a 4-core laptop CPU (i7-1165G7, no GPU). It wasn't profiled, and the gap from the 18 to 20 seconds measured on `dev` isn't explained.

### Search methods compared (starting chunks)

The following table shows all metrics on the starting chunks (209 chunks, before step 2a), on 53 `dev` questions:

| Method | Wording | Hit@1 | Hit@5 | Hit@20 | MRR@20 | nDCG@5 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `vector` | original | 0.623 | 0.830 | 0.962 | 0.707 | 0.726 |
| `hybrid` | original | 0.641 | 0.830 | 0.962 | 0.721 | 0.737 |
| `bm25` | original | 0.717 | 0.906 | 0.981 | 0.814 | 0.830 |
| `hybrid_bm25` | original | 0.774 | 0.906 | 1.000 | 0.828 | 0.842 |
| `vector` | reworded | 0.528 | 0.792 | 0.943 | 0.633 | 0.662 |
| `hybrid` | reworded | 0.528 | 0.792 | 0.943 | 0.633 | 0.662 |
| `bm25` | reworded | 0.547 | 0.792 | 0.887 | 0.661 | 0.686 |
| `hybrid_bm25` | reworded | 0.604 | 0.830 | 0.962 | 0.705 | 0.728 |

- On the original wording, `hybrid` scored better on 1 question and worse on none. The difference on nDCG@5 is +0.011 (95% interval 0.000 to +0.032), which is no measurable difference.
- On the reworded wording, `hybrid` and `vector` score the same on every question. The keyword side matches only `q092`, and that match doesn't change its rank.
- Rewording made `vector` worse on 8 questions and better on 1. The reworded numbers are the baseline for later steps; the original ones show how much copied words help.
- `bm25` (step 1, [spec](../specs/step01-bm25.md)) is BM25 word search with Norwegian stemming. On the original wording it leads `vector` on every metric: 16 questions better, 9 worse, nDCG@5 +0.104 (95% interval -0.008 to +0.213). The interval includes 0, so this is no measurable difference, and the copied words favor `bm25`.
- On the reworded wording, `bm25` and `vector` are level: 16 questions better, 13 worse, nDCG@5 +0.024 (95% interval -0.106 to +0.154). `bm25` finds the answer in the top 20 less often (0.887 against 0.943).
- `bm25` and `vector` miss different questions. On the reworded wording each misses 11 in the top 5, but only 4 of them are the same (`q046`, `q064`, `q082`, `q088`). This is the case for combining them in step 4.
- `hybrid_bm25` (step 4, [spec](../specs/step04-hybrid-bm25.md)) against `hybrid`, on nDCG@5:
  - Original wording: 13 questions better, 2 worse, +0.105 (95% interval +0.036 to +0.178). This is the first measurable gain, but the copied words help the BM25 side.
  - Reworded wording: 14 better (for example `q007`, `q043`, `q090`), 5 worse (`q009`, `q029`, `q035`, `q060`, `q072`), +0.067 (95% interval -0.021 to +0.156). No measurable difference.
  - Against `vector` and `bm25` alone on the reworded wording, it's ahead too (+0.067 and +0.043), but neither difference is measurable.
- Fusion found fewer extra answers than the different misses promised: `hybrid_bm25` still misses 9 reworded questions in the top 5, against 11 for each side alone.

### What changed since the pilot

The [pilot](step00-results.md) marked results by page and showed `hybrid` ahead. Part of that lead came from identical chunks that tie and appear in arbitrary order. Pages that answered a question could also be marked wrong. Version 2 marks by text, so identical chunks always get the same mark. It also drops questions made from the same text and questions their source text can't answer.

### Known flaws

- Some questions don't name the insurance, and policies give different amounts. Only the source policy's sentence counts. For example, `q064` and `q088` ask about the same theft limit, and the correct amount differs between two home policies.
- The same sentence with a small difference in wording counts as wrong.
- An LLM picked the answer sentences and checked most `test` questions. The `dev` questions aren't hand-checked yet. To check them, run `python -m src.evals.retrieval_eval check --split dev`.
- The questions come from the policy text, so real questions are probably harder. An LLM wrote the reworded questions, so they aren't real user questions either.
- With 53 questions, only large differences are measurable.
- Source chunks were picked with a fixed seed, evenly across the 5 PDFs, but without a minimum length. Some were page tails that answer nothing; 4 such questions were dropped.

### Run the retrieval evaluation

| Command | Does |
| :--- | :--- |
| `python -m src.evals.retrieval_eval generate` | Writes the question file, once (paid LLM calls). New questions need an `answer` field before scoring |
| `python -m src.evals.retrieval_eval check` | Hand-checks the `test` questions |
| `python -m src.evals.retrieval_eval answers` | Lists answer sentences that no chunk contains |
| `python -m src.evals.retrieval_eval run --mode vector` | Scores `vector` on `dev` and logs the run |
| `python -m src.evals.retrieval_eval run --mode hybrid --baseline RUN_ID` | Scores and compares with an earlier run |
| `python -m src.evals.retrieval_eval run --mode vector --wording reworded` | Scores with the reworded questions |
| `python -m src.evals.retrieval_eval run --mode bm25` | Scores BM25, with no API call |
| `python -m src.evals.retrieval_eval run --mode hybrid_bm25` | Scores `vector` plus BM25 |
| `python -m src.evals.retrieval_eval run --mode hybrid_bm25_rerank` | Scores `hybrid_bm25` plus the reranker. Needs `pip install -r requirements-rerank.txt` (CPU `torch`). The first run downloads the model (2.2 GB) |
| `python -m src.evals.retrieval_eval run --mode hybrid_bm25_rerank_gte` | Scores `hybrid_bm25` plus the lighter reranker. Same install. The first run downloads the model (600 MB) |

Replace `RUN_ID` with the ID that an earlier run printed. `run` needs committed code.
