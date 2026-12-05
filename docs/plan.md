# Retrieval improvement plan

Evaluation comes first. Each step changes one thing and logs one result.

| Step | Change | Needs new embeddings |
| :---: | :--- | :--- |
| 0 | Retrieval-only evaluation ([spec](specs/step00-retrieval-eval.md)). Done: `vector` and `hybrid` scored | Queries, once |
| 1 | BM25 alone, using `bm25s` with a Norwegian stemmer ([spec](specs/step01-bm25.md)). Done: level with `vector` on reworded questions, misses different ones | No |
| 2a | Bug fix, table-aware extraction: two-column tables (`Omfattes` / `Omfattes ikke`) written as labeled text instead of mixed columns ([spec](specs/step02a-table-extraction.md)). Done: no measurable change in retrieval | All chunks |
| 2b | Sentence chunking (regular expression, from an audit of the PDFs), chunks allowed to cross pages ([spec](specs/step02b-sentence-chunking.md)). Done: 183 chunks, none under 300 characters, no measurable change in retrieval | All chunks |
| 3 | Identical chunks stored once, with every source page ([spec](specs/step03-duplicate-chunks.md)). Done: 164 rows from 183, no embedding calls, no measurable change in retrieval | No |
| 4 | Hybrid with Reciprocal Rank Fusion (BM25 and dense) ([spec](specs/step04-hybrid-bm25.md)). Done: `hybrid_bm25`, ahead of `hybrid` on both wordings, measurable only on the original | No |
| 5 | Reranker on the top 20 ([spec](specs/step05-reranker.md)). Done: `hybrid_bm25_rerank`, +0.107 nDCG@5 on the reworded wording (measurable), about 20 s per question on the CPU. Lighter `hybrid_bm25_rerank_gte`: about 7 s, no measurable gain, worse than bge on the reworded wording | No |
| 6 | Generation evaluation, with about 15 hand-graded answers, and a check that each answer cites the question's policy ([spec](specs/step06-generation-eval.md)). Done: 18 of 20 answers correct by hand and 1 partly, all 5 traps refused. The judge agrees on 16 of 20, and on 17 of 20 with the policy passage | No |
| 7 | Contextual retrieval: an LLM-written context per chunk, used by search only ([spec](specs/step07-contextual-retrieval.md)). Done: no measurable difference on any of the 6 runs (-0.032 to -0.001 nDCG@5). Helps questions that name a point (`q046`), hurts questions on the legal-aid terms all PDFs share. Search is back to the chunk text alone; the answer run was skipped | All chunks |
| 8 | Citation file names: the prompt labels file and page apart, and the answer schema allows only the retrieved files ([spec](specs/step08-citation-doc-name.md)). Done: every citation names a real PDF; `q031` passes 3 more checks, `q066` fails a quote check by one letter | No |
| 9 | Judge majority of 3: `judge --votes 3` ([spec](specs/step09-judge-majority.md)). Done: majorities repeat on 18 of 20 answers against about 16 for single votes, but agree no more with the human grades (15 and 14 of 20, against 14.8 for a single vote). Most disagreements are systematic: refusals graded as no refusal | No |
| 10 | Judge v3: "not in the excerpts" counts as a trap refusal ([spec](specs/step10-judge-trap-rule.md)). Done: on the step 6 answers traps 5 of 5 (v2: 3); on the held-out step 8 answers no change, as v2 already got the traps right. Answerable misses unchanged (`q092`, `q088`, `q029`, `q033`). Default stays v2 | No |
| 11 | Answer language: prompt line and a `language` check, checks version 3 ([spec](specs/step11-answer-language.md)). Done: `q033` back in Norwegian, 20 of 20 pass; human grades 17 correct, 2 partly, 1 wrong | No |
| 12 | API default: `/ask` and `ask()` use `hybrid_bm25`, the best mode without the 20-second reranker. The BM25 index is built at startup | No |
| End | Score the `test` questions once. Done: `hybrid_bm25` 0.976 / 0.871 nDCG@5 (original / reworded), measurably ahead of `hybrid` and `vector` on the original wording. The reranker shows no measurable gain on `test` | Queries, once |

## Part 2: production concerns

Part 1 measured search and answers. Part 2 adds what a service needs around them. Same rules: a spec, approval, code, a run and a README result per step.

| Step | Change | Cost |
| :---: | :--- | :--- |
| 13 | Guardrails: input checks (prompt injection, off-topic, personal data) and output checks (citations, language) in `ask()` and `/ask`, scored on a committed attack and normal set ([spec](specs/step13-guardrails.md)). Done: rules block 7 of 10 injections and mask 8 of 8; with the classifier 10 of 10 and 7 of 7 off-topic, no false blocks | Under $0.01 per run |
| 14 | Ragas: `faithfulness`, `context_precision` and `context_recall` on the 20 saved answers of the step 11 run, graded by `gpt-5-nano`, and their agreement with the human grades. Checks the standard tool against the measures here, as step 6 checked the judge ([spec](specs/step14-ragas.md)). Done: 3 runs for $0.062. Context recall finds the missed answer but scores 2 easy ones low; faithfulness varies between runs and marks bare "Ja."/"Nei." unsupported. No information beyond the code checks and human grades | About $0.05 |
| 15 | Agent: `gpt-5-mini` with `search`, `read_page` and `answer` tools in a hand-written loop (at most 6 rounds), scored on the 20 answer questions against `ask()` ([spec](specs/step15-agent.md)). Done: by hand 18 correct, 1 partly, 1 wrong against 17, 2, 1 for `ask()`; by the judge 12 correct against 18. It costs 1.5 times as much and takes 2.2 times the median latency. One search on 19 of 20 questions, so these questions can't show a gain | About $0.10 |
| 16 | CI eval gate: GitHub Actions runs the retrieval evaluation and the guardrail rule checks on every push, with saved embeddings and no API key, and fails on a regression. Skipped: the unit tests already run on every push (`.github/workflows/ci.yml`), and the gate would add little | $0 |
| 17 | Deploy on Azure: the API and the agent in Azure Container Apps, answers from Azure OpenAI (`gpt-5-mini`, managed identity, no API key in the cloud), Postgres with pgvector on Neon, all in Terraform. `/ask` and `/ask/agent` behind an API key, a rate limit and a daily cap, reachable from a phone ([spec](specs/step17-deploy-azure.md)) | $0 at light use; about $0.0016 per question, $0.03 for one eval run |
| 18 | Continuous deployment: GitHub Actions builds the image and deploys it on every push to main once the tests pass, logged in to Azure with OIDC | $0 |
| 20 | Mobile chat first: `/chat` uses the existing `/ask` endpoint and shows a waiting indicator, followed by the complete answer, citations and guard record. The demo key lives in memory only. | No extra hosting |
| 19 | Streaming and request metrics after mobile chat: `/ask/stream` with server-sent events; tokens, cost and latency logged per request, with a report ([spec](specs/step19-streaming-metrics.md)). Wire streaming into `/chat`. | About $0.05 |
| 21 | Write-up: a short article on what was measured and what didn't help | $0 |

## Ideas, not yet ordered

Collected 2026-12-03. Each becomes a step with a spec when it is picked.

| Idea | What | Cost |
| :--- | :--- | :--- |
| Two-policy questions | 10 to 15 questions that need passages from two policies (for example glass damage in both `ansvar` and `kasko`), each with one answer sentence per policy. Scored on whether both sentences are retrieved, `ask()` against the agent. The 20 answer questions have none, so they can't show what the agent adds | About $0.05 |
| LoRA classifier | Replace the `gpt-5-nano` guardrail classifier with a small Norwegian model fine-tuned with LoRA on synthetic data; compare on the 40 guardrail items | $0 (local CPU), a few cents of synthetic data |
| Tracing | OpenTelemetry spans for guard, search and generation, viewable in Phoenix locally | $0 |
| Multimodal | A vision model reads the PDF tables, compared with the step 2a text | About $0.10 |

## Rules

- Each step gets a spec, approval, code, a run and a result in the README with its flaws.
- The retrieval questions are generated once and committed. Later steps reuse them.
- Each question stores its answer sentence. A chunk is correct if it contains it, so the labels survive re-chunking.
- A change to the scorer gets a new version number. Compare numbers only within one version.
- Report chunk sizes with every chunking change: larger chunks contain a sentence more easily.
- Tune on the `dev` questions. Use the `test` questions for final numbers.
- Each logged run stores its Git commit.
- Don't run `reset chunks` while the embedding API is unavailable: the table stays empty until the next ingest. The ingest itself computes all embeddings before it replaces the table, so a failed API call leaves the chunks as they were.

## Decisions

- Embeddings stay on Gemini, using the free tier. The free tier can use the data you send to improve Google products.
- The model stays `gemini-embedding-2-preview`. Query embedding works with the current API key. The pricing page lists only `gemini-embedding-2`, and changing the model means re-embedding all chunks.
- The judge for step 6 is `gpt-5-nano` (OpenAI, paid), with the generator `gpt-5-mini`. The Gemini key had no credit.
