# Step 3: store identical chunks once

Status: approved 2026-11-29.

## Goal

Store each chunk text once, with every page it comes from. Today 16 texts are stored more than once: 183 rows hold 166 distinct texts. 10 are shared by the two car policies (`fremtind_bil_ansvar.pdf`, `fremtind_bil_kasko.pdf`), 4 by the two home contents policies (`fremtind_innbo_standard.pdf`, `fremtind_innbo_topp.pdf`), and 2 span a car and a home policy. Two copies of one text can take two of the top 5 places, which pushes another chunk out.

## Non-goals

- Near-copies: the same paragraph cut at different points in two policies, so one copy holds a sentence the other lacks. 41 pairs share at least half their 5-word runs (4 share 90% or more). Merging them would lose text, so they stay separate rows. Dropping near-copies from search results (MMR) or a reranker (step 5) can handle them later.
- Changing the chunking or the extraction.

## Design

- The ingest groups chunks by a key: the text with the list marks `•` and `·` unified and whitespace collapsed. Each group becomes one row and keeps the text of its first chunk. 2 pairs differ only in the list mark, so 183 rows become 164.
- `doc_name` and `page_number` keep the first source, in the order the PDFs are read, so existing code keeps working.
- A new column `sources JSONB` lists every source as `{"doc_name", "page_number"}`.
- Search results carry `sources`. The API returns them, so an answer cites every page that has the text.
- Embedding reuse: the ingest takes the vector of a row in the current table whose text is identical to the kept text, and calls the API only for new texts. This step has no new texts, so it calls no API.

## Evaluation

- The scorer counts only the first correct chunk, so a removed copy can't lower a score by itself. BM25 term statistics change slightly, because fewer rows hold the shared words.
- Before scoring: the answer check, as in step 2b.
- Run all four modes on both wordings: 8 runs, each compared with the same mode and wording on the step 2b chunks.
- The README reports how often a duplicate took a top 5 place in the step 2b runs, how many questions moved, and the near-copy counts.

## Known flaws

- A question about one policy can now be answered from a row whose first source is another policy. The text is the same and `sources` lists both, but the retrieval scorer doesn't check sources. Step 6 checks that an answer cites the question's policy.
- With 53 questions, only large differences are measurable.

## Cost

No embedding calls: every text already has a vector.

## Acceptance criteria

1. Unit tests: identical texts, and texts that differ only in the list mark, become one row with all sources in reading order. Different texts stay apart. Vectors are reused for identical texts, and the API is called only for new ones.
1. The schema change works on an existing database.
1. The API response lists all sources of a chunk.
1. All 8 runs are logged, with comparisons and a chunk snapshot.
1. The unit tests call no API and need no database.
