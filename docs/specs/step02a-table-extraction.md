# Step 2a: table-aware extraction

Status: approved 2026-11-29.

## Goal

Stop mixing the two columns of the cover tables. The policies list what is covered and what isn't in two-column tables with the header `Omfattes` / `Omfattes ikke` or `Dekkes` / `Dekkes ikke`. `page.get_text()` writes the right column into the middle of the left one, so a chunk can't tell covered items from excluded ones.

## Non-goals

- Changing the chunking. Chunks are still cut every 1,200 characters per page. Step 2b changes that.
- Rewriting the data tables (bonus, deductions per year, deductibles). They are read row by row and stay as today.

## Design

`src/ingestion/extract.py` writes each cover table as `Omfattes: <left column> Omfattes ikke: <right column>` where the table stands. An empty column is left out. Other text keeps its order.

- A table is found by its header row: `Omfattes` or `Dekkes` on the left and `... ikke` on the right, on the same line.
- Its area comes from `find_tables()`. When `find_tables()` misses it, the area runs from the header to the next table, the next section heading or the page end.
- A line belongs to the right column if it starts at x 280 or more. Left column lines start at x 45 to 75, right column lines at x 284 to 312.
- A table that ends within 80 points of the page bottom can continue on the next page. A headerless table, or right-column lines, above y 120 on the next page continue it and take its labels.

Audit of the 5 PDFs: 118 tables, 97 with a header and 21 continued. No right-column text is left outside a table, except the `Vilkårs id` lines and the data tables. Only header words change: no other word is lost or added.

## Safe ingest

The ingest computes all embeddings before it changes the `chunks` table, then replaces the table in one transaction. A failed API call leaves the table as it was.

## Evaluation

- All 78 answer sentences are still in the new chunks, so none is re-picked.
- Run all four modes on both wordings: 8 runs, each compared with the same mode and wording on the old chunks.

## Cost

209 chunks, in 5 embedding calls on the free Gemini tier.

## Acceptance criteria

1. Unit tests on generated PDFs: columns written apart, a table ending at the next heading, a continuation with the previous page's labels, no continuation after a table that ended mid-page, other text in order.
1. A failing embedding call leaves the `chunks` table unchanged.
1. All 8 runs are logged, with comparisons and a chunk snapshot.
