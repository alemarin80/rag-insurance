# Step 5: reranker on the top 20

Status: approved 2026-11-29.

## Goal

Reorder the top 20 chunks of `hybrid_bm25` with a cross-encoder, a model that reads the question and each chunk together and scores how well the chunk answers it. Measure whether the right chunk moves into the top 5 and to place 1, and what it costs in time.

## Non-goals

- Reranking other search methods. `hybrid_bm25` is the best method today, so it is the one to improve.
- Changing the API's default search method. That decision comes after the results.
- Fine-tuning the model or tuning the number of candidates.

## Design

- Model: `BAAI/bge-reranker-v2-m3`, multilingual (Norwegian included), Apache 2.0 license, about 2.3 GB. It runs locally on the CPU, so it has no API cost. The machine has 8 cores and 31 GB of memory, and no GPU.
- Library: `sentence-transformers` `CrossEncoder`, with the CPU build of `torch`. Both are pinned in `requirements.txt`. Inputs are cut at 512 tokens, the length the model was trained on. A 1,200-character chunk is about 300 to 400 tokens.
- New search method `hybrid_bm25_rerank` in `src/retrieval/search.py`: take the `hybrid_bm25` top 20, score each pair (question, chunk), and sort by score. Ties keep the `hybrid_bm25` order.
- The model loads once per process. The run record stores the model name, its revision, the library versions and the number of candidates (20).

## Evaluation

- Run `hybrid_bm25_rerank` on `dev` with both wordings: 2 runs, each compared with `hybrid_bm25` on the step 3 chunks.
- The reranker only reorders the top 20, so Hit@20 can't change. The measure is nDCG@5, Hit@1 and MRR@20.
- Report the median and 95th percentile search time per question, next to `hybrid_bm25`.

## Known flaws

- With 53 questions, only large differences are measurable.
- The first run downloads the model from Hugging Face. Later runs use the local copy.
- The search time on this CPU doesn't predict the time on a server.

## Cost

No API calls. Queries use cached embeddings. About 3 GB of disk for the model and `torch`.

## Acceptance criteria

1. Unit tests with a fake scorer: the method reorders the candidates by score, keeps the input order on ties, and returns no chunk that wasn't a candidate. The tests download no model and call no API.
1. Both runs are logged, with comparisons, search times and the model revision.
1. The README gets a section with the results and the time cost.
