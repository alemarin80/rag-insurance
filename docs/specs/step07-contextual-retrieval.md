# Step 7: contextual retrieval

Status: approved 2026-11-29. Done 2026-11-30: no measurable gain, so search uses the chunk text alone again. The answer run (evaluation item 2) was skipped. The contexts are written by `gpt-5-mini`, not `gpt-5-nano`: the first `gpt-5-nano` pass returned English or notes about the task for 62 of 164 chunks. See the README section "Chunk contexts (step 7)".

## Goal

Give each chunk a short context, written by an LLM from the whole policy, so search can tell chunks from different policies and sections apart. Measure it on retrieval first, then on the answers.

Two step 6 cases point to this:

- `q046` asks about point 5.3 "i skadevilkårene". Search returned no chunk with 5.3, partly because the chunk text doesn't say which policy or section it belongs to.
- `q092` and `q029`: the answer mixed rules from several policies, or missed that a sentence sits under the legal-aid exclusions.

## Non-goals

- Changing the chunks, the embedding model, the search methods, the prompt or the generator.
- Showing the context to the generator. The generator gets the chunk text as now, so the step changes only what search sees.
- A rule-based header (policy name plus the nearest section heading, without an LLM). That is cheaper and repeatable, and it is the fallback if this step shows no gain.

## Design

- For each of the 164 chunks, `gpt-5-nano` gets the whole policy text and the chunk. It writes 1 to 2 Norwegian sentences: which policy, which section and point, and whether the chunk lists what is covered or not covered. Instructions follow Anthropic's contextual retrieval recipe, with the policy text first so that the provider's prompt cache can reuse it.
- The contexts go to `data/chunk_contexts.jsonl`, committed, keyed by the SHA-256 of the chunk text, with the model and prompt hash. A later ingest reuses them and makes no new calls for unchanged chunks.
- A new column `context` in `chunks`. Search uses `context + chunk text` for the embedding and for BM25. The stored `content`, the scorer and the generator still use the chunk text alone, so the answer sentences keep matching.
- The 164 chunks are embedded again with `gemini-embedding-2-preview` (free tier). Query embeddings don't change.
- `CHUNKING` stays the same. A new constant `CONTEXT` (for example `"llm-gpt-5-nano-1"`) goes into the run records.

## Evaluation

1. Retrieval: run `vector`, `bm25` and `hybrid_bm25` on `dev` with both wordings, 6 runs, each compared with the step 3 run of the same method. Report nDCG@5, Hit@1, Hit@5 and MRR@20 with the paired bootstrap, as in earlier steps. No reranker runs, since they take 20 seconds per question. They can follow if `hybrid_bm25` gains.
1. Answers: one step 6 run on the same 20 questions, checks version 2, judge v2, and new human grades for the answers that changed. Compare with the step 6 run.
1. Print 10 contexts in the report, so a reader can see what the LLM wrote.

## Known flaws

- An LLM writes the contexts, so they can be wrong. A wrong context can send search to the wrong policy. The 10 printed contexts are the only check.
- The contexts aren't repeatable: a second call can write a different one. The committed file fixes them for this project.
- With 53 questions, only a difference of about 0.07 to 0.1 nDCG@5 is measurable.
- The step 6 comparison has only 20 answers.

## Cost

- Contexts: 164 calls. Each call has the whole policy (about 6,000 to 15,000 tokens) and returns about 100 tokens plus reasoning. About 1.9 million input tokens in total, about $0.10 to $0.15 on `gpt-5-nano` without the prompt cache, and less with it. I check the current price before the run.
- Embeddings: 164 chunk embeddings on the Gemini free tier.
- Answers: about $0.05 for the step 6 run and judge.
- Nothing runs before a cost estimate is approved.

## Acceptance criteria

1. Unit tests: the context file is reused by text hash, search sees `context + text`, and the scorer still matches on the chunk text alone. No API call.
1. The 6 retrieval runs and the step 6 run are logged with comparisons.
1. The README gets the results, the 10 sample contexts, the cost, and the flaws.
