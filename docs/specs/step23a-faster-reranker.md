# Step 23a: a faster reranker

Status: approved 2026-12-09.

## Goal

In step 22 the reranker (`vector_rerank`: `BAAI/bge-reranker-v2-m3` on the top 20 `vector` results) gained +0.12 nDCG@5 on one-chunk questions on both `dev2` and `test2`. But it takes a median of 16 seconds per search on the laptop CPU (i7-1165G7, 4 cores, 8 threads), against 11 ms without it, so it stays out of the demo. Find out where the time goes and make it faster without losing the gain, using only free, local changes.

## Non-goals

- Deploying the reranker. Whether the demo can afford it is a later decision, once the speed is known.
- GPUs and hosted rerankers (Cohere, Azure AI Search). They cost money or need new accounts.
- New reranker models. Step 5 found the smaller gte model measurably worse; trying more models is a separate step.
- Two-chunk questions. The reranker doesn't help them, and that won't change by making it faster.

## Steps

1. Profile one search on 10 `dev2` questions: model time against the rest, the padded input length, the batch size (sentence-transformers predicts 20 pairs in one batch by default) and the torch thread count. If there is a plain fix (threads, padding), apply it first and report the speed-up.
2. Measure on `dev2`, one setting at a time, against today's reranker:

   | Setting | Today | Tried |
   | :--- | :--- | :--- |
   | Candidates reordered | 20 | 10 |
   | Tokens per question and chunk | 512 | 256 |
   | Model format | float32 PyTorch | ONNX, int8 dynamic quantization |

   Each run records the scores, the median and p95 search time, and the setting in the run file, as in step 22.
3. Combine the settings that passed into one configuration, run it on `dev2`, and then once on `test2`.

## Decision rule

- A setting passes if it is faster and not worse: its one-chunk nDCG@5 is at most 0.02 below today's reranker, and its 95% paired bootstrap interval includes 0 or lies above it.
- The final configuration is kept if it passes the same rule on `dev2`, and on `test2` it is still measurably better than `vector`, as today's reranker was (+0.124).
- Two-chunk scores are reported, not used to decide.
- Speed is measured on the same laptop, warm model, one search at a time, median over all `dev2` questions.

## Code

- `src/retrieval/search.py`: the candidate count, the token limit and the model format become settings of the rerank mode, recorded in `rerank_info`. The deployed API is unchanged.
- ONNX needs `optimum[onnxruntime]` in `requirements-rerank.txt`, pinned. The quantized model is made once by a script and kept out of git; its file hash goes in the run record.
- Tests: the settings reach the model, and the run records them.

## Cost

$0. The reranker runs on the laptop; the questions' embeddings are cached. About 10 `dev2` runs at up to 16 seconds per question: roughly 3 hours of CPU time, unattended.
