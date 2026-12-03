# Step 2b: sentence chunking

Status: approved 2026-11-29.

## Goal

Build on the step 2a extraction (`src/ingestion/extract.py`). Cut chunks at sentence ends instead of every 1,200 characters, and let a chunk cross a page break. Measure the effect on all four search methods with the same questions and answers.

Today 136 of 209 chunks are cut at exactly 1,200 characters, often mid-word, and 21 are page tails under 300 characters, for example chunk 209: `enandelen trekkes.`

## Non-goals

- Storing identical chunks once. Step 3 does that.
- Changing the chunk size. The limit stays 1,200 characters, so only the cut points change.
- Tuning the size or the overlap.

## Design

- Text: the pages from `document_pages()` (step 2a) are joined into one text, with whitespace collapsed as today. The code keeps the character offset where each page starts.
- Sentences: `split_sentences()` in `src/ingestion/ingest.py`, a regular expression with a few exceptions, from an audit of the 5 PDFs. No NLP dependency: the audit found no case that the rules below can't handle.
  - Split after `.`, `!` or `?` followed by whitespace. The PDFs have no `!` or `?` at a sentence end.
  - Don't split after the abbreviations `jf.`, `nr.`, `pkt.`, `iht.`, `fal.`, `eks.` and `ca.`, whatever follows (`jf. FAL`, `jf. domstolloven`, `(eks. el-sparkesykkel`).
  - Don't split after a number with a period before a lowercase word (`16. juni`, `36. svangerskapsuke`), after a date before a year (`01.01. 2025`), or after a heading number that follows a sentence end (`eierskiftet. 2. Hvor gjelder`).
  - Split before the list marks `•` (reise) and `·` (the other 4 PDFs) when a capital letter or digit follows. Before a lowercase word, the mark continues a sentence (`Bonustap beregnes ikke ved · fører- og passasjerulykke`), 56 times in the PDFs.
  - Not handled, on purpose: the rare marks `Ø` (5 times) and `o` (10 times), which only lose a split point.
  - Decimals and section numbers have no space after the period (`10.7.1`, `01.01.2023`, `9,3`), so they never split.
  - Result on the 5 PDFs: 1,707 sentences, median 80 to 93 characters, longest 747, none over 1,200.
- Chunks: whole sentences are added until the next one would pass 1,200 characters. The next chunk starts with the last sentences of the previous one, up to 200 characters (the overlap). A sentence longer than 1,200 characters is cut by characters, as today.
- Pages: `page_number` is the page where the chunk starts. A chunk that crosses a page break is cited by its first page.
- `chunk_index` counts chunks within a document, not within a page.

## Safe ingest

Step 2a already embeds all chunks before it replaces the table. Before the run, I save a database dump of `chunks` to the scratchpad.

## Evaluation

- `source_text`, used by `check` and by the reworded-question test, reads the source chunks from a saved snapshot, not from the table, because questions point to per-page chunk indexes that step 2b removes. The snapshot is `results/chunks/f035c85de730feb9531c605f78ea49c9e472efef7a7a80bf3063e0d32ba23d5d.jsonl`: the chunks the questions were written from.
- Before scoring, a check lists every answer sentence that no new chunk contains. Such answers would count as misses. Each one is reported in the README.
- Run all four modes (`vector`, `hybrid`, `bm25`, `hybrid_bm25`) on both wordings: 8 runs. Each one compares with the same mode and wording on the step 2a chunks (runs `20261129T0731...` and `20261129T0732...`).
- The run line stores the new chunking settings, and the README reports the chunk count, the median and smallest size and the number under 300 characters.

## Known flaws

- Larger chunks contain an answer more easily. The size limit stays the same, but sentence chunks can be fuller on average, so part of a gain may come from size.
- The answer sentences were picked from the old chunks. A two-sentence answer can end up split between two new chunks.
- With 53 questions, only large differences are measurable.

## Cost

About 200 chunks to embed on the free Gemini tier, in batches of 50: about 5 API calls. Query embeddings are cached.

## Acceptance criteria

1. Unit tests: chunks end at sentence ends, stay within 1,200 characters, overlap by up to 200 characters, cross page breaks with the right `page_number`, and don't split at `jf.`.
1. The answer check runs before scoring and lists missing answers.
1. All 8 runs are logged, with comparisons and a chunk snapshot.
1. The unit tests call no API and need no database.
