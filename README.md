# A RAG chatbot for Norwegian insurance terms: from search experiments to a live demo

This independent prototype answers questions about Norwegian insurance terms and cites the policy chunks it used. It is not affiliated with any insurance company or intended for claims or coverage decisions.

It uses retrieval-augmented generation (RAG): it first searches the policy documents for relevant chunks (pieces of policy text up to about 1,200 characters), then a language model answers using only those chunks. The work focuses on measuring each step and improving it based on the results: how well search finds the right chunk, how good the answers are, and what the guardrails catch.

The clearest search result came from a benchmark of 217 questions, including questions that need two chunks or compare two policies. A reranker raised the held-out retrieval score (nDCG@5) from 0.748 to 0.873. A compressed copy of its model halved its time on a laptop CPU with practically the same score, but at 8 seconds per search it stays out of the demo for now. Combining keyword and semantic search tied semantic search on reworded questions and won on questions that use the policy's own words, so the demo uses the combination.

I deployed the API and phone-friendly chat on Azure, using Azure OpenAI for answer generation. GitHub Actions tests each push against stored guardrail and search results, deploys application changes, then asks the live chat 6 fixed questions. Azure Monitor alerts on errors, slow answers, failing checks and block spikes. Guardrails check each question before search and each answer before the chat shows it. The chat shows progress while it works, then either the checked answer or a refusal.

To run the prototype yourself, see the [quickstart](#quickstart).

## How I tested search

The corpus is five Fremtind policy documents covering home contents, vehicle, and travel insurance. To measure search, I needed questions with known answers. A language model wrote questions from chunks of the policies, each with its answer sentence copied from the chunk, so the score knows which chunks answer it. It does not score the chatbot's answer.

**217 questions of three kinds.** 141 need one chunk, 55 need two chunks of the same policy, and 21 compare the same point in two policies. Every question is worded so that it doesn't repeat four words in a row from its chunk, because a customer rarely quotes the policy. Two LLM reviewers checked and fixed the questions, I checked a sample by hand, and code checked that every answer sentence is copied exactly from its chunk.

**Development and test questions.** I compared search methods, chunk sizes and the reranker on 125 development questions, then scored the chosen settings once on 92 test questions built from different chunks. Picking the best of several options on the same questions flatters the winner, so only the test scores count as results. Each experiment started with a short written spec that fixed what to measure and how to decide.

**Scores.** For one-chunk questions, nDCG@5 rewards the right chunk near the top of the first five results. For two-chunk and comparison questions, all@5 is the share with every needed chunk in the first five.

## What I found

**A reranker is the one clear gain, but too slow for the demo.** A reranker is a second pass that reads the question alongside each candidate chunk and reorders the results. On the one-chunk test questions it raised nDCG@5 from 0.748 to 0.873 and put the right chunk first for 76% of questions instead of 56%. Most of that gain is ordering within the top 5, which the language model reads anyway; the right chunk reached the top 5 for 96% of questions instead of 89%. The gain was measurable on both the development and the test questions. It took a median of 16 seconds per search on a 4-core laptop CPU, against 11 milliseconds without it. Storing the model's weights as 8-bit integers instead of 32-bit numbers halved that to 8 seconds, with practically the same score on the test questions (0.871 against 0.873). Using only 10 candidates on top made it 4 times faster, but lost slightly more than the limit I had set in advance, so I didn't keep it. 8 seconds is still too slow for a chat, so the demo doesn't use the reranker yet; a GPU or a hosted reranker would.

**Combining keyword and semantic search ties semantic search alone, and I kept it.** Semantic search (Gemini embeddings stored with pgvector) finds chunks by meaning; keyword search (BM25) by shared words. I merged the two ranked lists with Reciprocal Rank Fusion (RRF), which scores each chunk by its rank in each list. On the reworded test questions the combination scored 0.752 against 0.748 for semantic search alone. In the early evaluation, where many questions used the policy's own words, it scored 0.976 against 0.836, a measurable gain. Real questions mix both styles, so the demo uses the combination. Its cost: on two-chunk questions it was lower than semantic search on both the development and the test questions, though not measurably.

**Questions that need two chunks are the weak spot.** Both chunks were in the first five results for only about half of them, with every method. The second chunk is often a deductible table or a cross-reference that shares little with the question, so it ranks just below the top five. The reranker doesn't help, because it scores each chunk on its own.

**Chunk size didn't matter.** Chunks of 600, 1,200 and 2,000 characters scored within measurement error of each other, so the demo keeps 1,200. Chunks that follow the policies' numbered sections, each starting with its heading, scored higher on every comparison (+0.05 to +0.08 nDCG@5 or all@5) but not measurably, so they aren't deployed yet. See the [search evaluation](docs/reports/search-evaluation.md).

**Early evaluation.** Before this benchmark, I ran the same kind of experiments on 93 simpler questions: one correct chunk each, many copying the policy's wording. Reading tables column by column, cutting chunks at sentence ends and storing identical chunks once didn't change search scores measurably; I kept them because they give the model cleaner text. Model-written notes on each chunk gave no measurable gain. The reranker gained on the development questions, but 25 test questions were too few to confirm it. See the [early search evaluation](docs/reports/early-search-evaluation.md).

**Generation was tested separately.** Finding the right chunk doesn't guarantee a correct answer: the model can still misread it, cite the wrong policy, or answer when it should refuse. So I graded 20 answers myself: 17 were correct. Of the other three, one failed at retrieval: the chunk with the answer never reached the model. Two failed at generation: one left out the definition it was asked for, and one read a legal-aid exclusion for boats as if the boat itself weren't insured. I used those grades to check how far an LLM judge could be trusted. That run tested the answer pipeline, not the deployed chat. I also tried Ragas, the standard tool for scoring RAG answers. On these answers it added nothing that the code checks and my grades hadn't already shown, and its faithfulness score changed between runs. Its relevance score was unreliable too, even with its questions forced into Norwegian. See the [answer evaluation](docs/reports/answer-evaluation.md).

**Letting the model search again didn't pay off.** In an agent version, the model decided when to search again. It gave 18 correct answers versus 17, but took 2.2 times as long at the median. Almost every question needed only one search, so these questions couldn't show a gain. I kept the regular approach.

## Architecture

![The phone demo and its guardrails are on the left, policy ingestion and the shared RAG pipeline are in the center, and the offline retrieval and answer benchmarks are on the right.](docs/flowchart-horizontal-v2.svg)

The diagram has three parts. The sections below follow it from left to right.

### Phone demo

- **Chat and API** (`src/api/app.py`): FastAPI runs on Azure Container Apps and serves the chat at `/chat`. The phone sends each question to `POST /ask/stream` and receives status updates while the API searches, generates, and checks the answer. The answer and citations arrive only after the checks finish, so the phone never shows a draft. `/ask` returns the same result as JSON. In one live test, the first update arrived after 0.53 seconds and the checked answer, with two citations, after 7.11 seconds. That shows the app gave feedback while I waited, not how long a typical request takes.
- **Input guardrail** (`src/guardrails.py`): Before search, it masks personal data such as national ID and phone numbers, and blocks prompt injections, harmful questions and off-topic questions, using rules, Azure AI Content Safety and an LLM classifier, cheapest first. A blocked question gets a refusal without a search. On 62 test questions it blocked all 10 harmful ones and none of 8 insurance questions about assault, theft or fire.
- **Output guardrail** (`src/guardrails.py`): After generation, it checks that each citation points to a retrieved chunk and that the answer is in Norwegian. If a check fails, the phone gets a refusal instead of the draft answer. See [Guardrails](docs/reports/answer-evaluation.md#guardrails).

The [deployment guide](docs/deployment.md) covers the hosted setup, release checks, access controls, and budget alerts.

### Policy ingestion and RAG pipeline

- **Ingestion** (`src/ingestion/`): Extracts the text of each policy PDF, splits it into chunks, and embeds each chunk with `gemini-embedding-2-preview` at 768 dimensions. Sentences are added to a chunk until the next one would pass 1,200 characters. The next chunk starts with the last sentences of the previous one, up to 200 characters. A chunk can cross a page break and is cited by its first page.
- **Storage**: PostgreSQL 16 with `pgvector` stores the chunks and their embeddings in an HNSW (Hierarchical Navigable Small World) index. Development uses a local PostgreSQL; the hosted demo uses Neon. Embeddings always come from Gemini, so the index doesn't change when the generator or the judge changes.
- **1. Retrieve** (`src/retrieval/`): `hybrid_bm25`, the API default, merges vector search with an in-memory BM25 word search (`src/retrieval/bm25.py`). Reciprocal Rank Fusion adds `1 / (60 + rank)` for each list a chunk appears in. The top 5 chunks go to the generator. An earlier `hybrid` mode used PostgreSQL keyword search instead of BM25. Its `plainto_tsquery` requires every query word to match, and matched only 4 of the 217 benchmark questions, so that mode ranks almost only by meaning.
- **2. Generate** (`src/generation/rag.py`): `ask()` sends the question and the chunks to the configured LLM; the hosted demo uses Azure OpenAI (GPT-5.4 mini). The answer is validated with Pydantic and cites `[doc_name, page_number, quote]`. It refuses when the chunks don't answer the question.

### Offline evaluation

- **Benchmark questions** (`data/`): `data/retrieval_eval2.jsonl` holds the 217 search questions (splits `dev2` and `test2`); `data/retrieval_eval.jsonl` the 93 early-evaluation questions. `data/generation_eval.jsonl` holds 20 answer questions, 5 of them traps that the policies can't answer.
- **Score retrieval** (`src/evals/retrieval_eval2.py`): Scores each search method's ranking with no LLM call. The guardrails and the generator aren't involved. Every run is logged to `results/retrieval_runs2.jsonl`, and its per-question rankings to `results/runs2/`. The early evaluation used `src/evals/retrieval_eval.py`.
- **Grade answers** (`src/evals/generation_eval.py`): Runs the 20 answer questions through `ask()`, checks each answer's citations in code, and compares an LLM judge with human grades (`data/generation_grades.jsonl`).

## Limits

**One good refusal isn't a refusal rate.** I asked the demo for a house-insurance deductible. The collection has no house-insurance policy, and the demo correctly refused to give a number instead of quoting another policy. That is one observation, not a measured refusal rate.

**The deployed chat's answer quality isn't measured.** I reran the 20-question answer evaluation with Azure OpenAI, calling the pipeline directly rather than the deployed service. Citing the right policy stayed at 14 of 15, but answering or refusing correctly fell from 18 of 20 to 16 of 20. The model and the environment changed together, so I can't say why.

**The answer tests are small, and all questions are synthetic.** The answer evaluation used 20 questions, so only large differences are measurable. The search questions now include two-chunk and comparison questions, but an LLM wrote or rewrote every one of them, so real customer wording may differ.

**Each question stands alone.** The API takes a single question with no chat history, so a follow-up such as "and for Topp?" loses its context. Follow-up questions are neither supported nor tested.

**When is a cited answer enough?** A question one policy answers, a comparison between policies, and a question the collection can't answer need different checks. The demo doesn't show when an insurer should rely on an answer or hand the question to a person.

## Quickstart

See [Run the prototype locally](docs/quickstart.md). The policy PDFs aren't stored in the repository; the quickstart links to Fremtind's published copies. Four of them still match the files behind the published scores; the travel policy has since been updated.
