# A RAG chatbot for Norwegian insurance terms: from search experiments to a live demo

This independent prototype answers questions about Norwegian insurance terms and cites the policy chunks it used. It is not affiliated with any insurance company or intended for claims or coverage decisions.

It uses retrieval-augmented generation (RAG): it first searches the policy documents for relevant chunks (pieces of policy text up to about 1,200 characters), then a language model answers using only those chunks. The work focuses on measuring each step and improving it based on the results: how well search finds the right chunk, how good the answers are, and what the guardrails catch.

The biggest improvement in RAG performance came from changing search. Combining keyword search with semantic search raised the held-out retrieval score (nDCG@5) from 0.836 to 0.976 on the original question wording. I also tested a reranker. On a larger, harder held-out set it gained measurably, but at 16 seconds per search on a laptop CPU it stays out of the demo for now.

I deployed the API and phone-friendly chat on Azure, using Azure OpenAI for answer generation. GitHub Actions tests and deploys application changes. Guardrails check each question before search and each answer before the chat shows it. The chat shows progress while it works, then either the checked answer or a refusal.

To run the prototype yourself, see the [quickstart](#quickstart).

## How I tested search

The corpus is five Fremtind policy documents covering home contents, vehicle, and travel insurance. To measure search, I needed questions with known answers. A language model wrote each question from one chunk of the policies, so every question points to the chunk that answers it. The retrieval score, nDCG@5, rewards finding the right chunk near the top of the first five search results. It does not score the chatbot's answer.

**Development and test questions.** To evaluate choices such as how to cut the policies into chunks and which search method to use, I used 53 development questions. Only at the end did I score the methods on 25 test questions I hadn't used.

The changes I tried on the development questions:

- **Step 1:** added BM25 keyword search next to semantic search.
- **Steps 2a to 3:** read tables column by column, cut chunks at sentence ends instead of every 1,200 characters, and stored identical chunks once. Search scores didn't change measurably. I kept these changes because they give the model cleaner text to answer from.
- **Step 4:** combined BM25 and semantic search with Reciprocal Rank Fusion. Kept, and deployed.
- **Step 5:** a reranker. It was the largest gain on the development questions, but the test questions didn't confirm it (see below).
- **Step 7:** model-written notes describing where each chunk sits in its policy. No measurable gain, so search doesn't use them by default.

Many of the generated questions copied the policy text word for word. That flatters keyword search, because a customer rarely quotes the policy they're asking about. So every question that repeated four or more words in a row from its source chunk got a reworded version with the same answer, written by an LLM: 23 development questions and 12 test questions. I scored each search method on both versions. "Original wording" uses the questions as generated. "Reworded wording" uses the rewrite where one exists and the original question otherwise.

## What I found

**Combining search methods was the most robust choice.** Semantic search (Gemini embeddings stored with pgvector) helped when a question used different words from the policy. Keyword search (BM25) sometimes found chunks that semantic search missed. On the reworded development questions, each method missed the right chunk in its first five results for 11 questions, and only four of those were missed by both. So I merged the two ranked lists with Reciprocal Rank Fusion (RRF), which scores each chunk by its rank in each list.

On the held-out test questions with original wording, the combined search scored 0.976, up from 0.836 for semantic search alone, and 0.125 higher than an earlier combination that used PostgreSQL's keyword search. Both gains were measurable. On the reworded wording, it scored 0.871 versus 0.752, but that difference was less certain. Keyword search alone scored 0.956 on the original wording and 0.793 on the reworded wording. Combined search was higher on both, but neither gap over keyword search was measurable.

**The reranker didn't earn its place in the demo.** A reranker is a second pass that reads the question alongside each candidate chunk and reorders the results. It was the largest gain on the development questions (+0.107, reworded wording), but the test questions didn't confirm it (+0.045 and -0.020, neither measurable), so I deployed the combined search without it. It was also slow: a median of about 30 seconds per question versus 20 milliseconds without it. That's roughly what to expect from a large model scoring 20 chunks on a 4-core laptop CPU without a GPU. I didn't profile it or try to speed it up, because there was no quality gain to pay for. Adding model-written notes to the chunks also gave no measurable overall gain. See the [search experiments](docs/reports/retrieval-steps.md). A larger test later confirmed a gain (next paragraph).

**Larger, harder question sets changed two conclusions.** I rebuilt the benchmark with 217 questions (125 for development, 92 held out), including questions that need two chunks or compare two policies, all worded differently from the policy text. On these, the reranker gained +0.12 nDCG@5 on one-chunk questions, measurable on both sets, but at 16 seconds per search on a CPU it stays out of the demo. Combined search tied semantic search alone; I kept it because it won clearly when questions used the policy's own words. Questions that need two chunks were the weak spot for every method: both chunks were in the first five results for only about half of them. See the [step 22 report](docs/reports/step22-search-redo.md).

**Generation was tested separately.** Finding the right chunk doesn't guarantee a correct answer: the model can still misread it, cite the wrong policy, or answer when it should refuse. So I graded 20 answers myself: 17 were correct. Of the other three, one failed at retrieval: the chunk with the answer never reached the model. Two failed at generation: one left out the definition it was asked for, and one read a legal-aid exclusion for boats as if the boat itself weren't insured. I used those grades to check how far an LLM judge could be trusted. That run tested the answer pipeline, not the deployed chat. I also tried Ragas, the standard tool for scoring RAG answers. On these answers it added nothing that the code checks and my grades hadn't already shown, and its faithfulness score changed between runs. Its relevance score was unreliable too, even with its questions forced into Norwegian. See the [answer evaluation](docs/reports/answer-evaluation.md).

**Letting the model search again didn't pay off.** In an agent version, the model decided when to search again. It gave 18 correct answers versus 17, but took 2.2 times as long at the median. Almost every question needed only one search, so these questions couldn't show a gain. I kept the regular approach.

## Architecture

![The phone demo and its guardrails are on the left, policy ingestion and the shared RAG pipeline are in the center, and the offline retrieval and answer benchmarks are on the right.](docs/flowchart-horizontal-v2.svg)

The diagram has three parts. The sections below follow it from left to right.

### Phone demo

- **Chat and API** (`src/api/app.py`): FastAPI runs on Azure Container Apps and serves the chat at `/chat`. The phone sends each question to `POST /ask/stream` and receives status updates while the API searches, generates, and checks the answer. The answer and citations arrive only after the checks finish, so the phone never shows a draft. `/ask` returns the same result as JSON. In one live test, the first update arrived after 0.53 seconds and the checked answer, with two citations, after 7.11 seconds. That shows the app gave feedback while I waited, not how long a typical request takes.
- **Input guardrail** (`src/guardrails.py`): Before search, it masks personal data such as national ID and phone numbers, and blocks prompt injections and off-topic questions. A blocked question gets a refusal without a search.
- **Output guardrail** (`src/guardrails.py`): After generation, it checks that each citation points to a retrieved chunk and that the answer is in Norwegian. If a check fails, the phone gets a refusal instead of the draft answer. See [Guardrails](docs/reports/answer-evaluation.md#guardrails-step-13).

The [deployment guide](docs/deployment.md) covers the hosted setup, release checks, access controls, and budget alerts.

### Policy ingestion and RAG pipeline

- **Ingestion** (`src/ingestion/`): Extracts the text of each policy PDF, splits it into chunks, and embeds each chunk with `gemini-embedding-2-preview` at 768 dimensions. Sentences are added to a chunk until the next one would pass 1,200 characters. The next chunk starts with the last sentences of the previous one, up to 200 characters. A chunk can cross a page break and is cited by its first page.
- **Storage**: PostgreSQL 16 with `pgvector` stores the chunks and their embeddings in an HNSW (Hierarchical Navigable Small World) index. Development uses a local PostgreSQL; the hosted demo uses Neon. Embeddings always come from Gemini, so the index doesn't change when the generator or the judge changes.
- **1. Retrieve** (`src/retrieval/`): `hybrid_bm25`, the API default, merges vector search with an in-memory BM25 word search (`src/retrieval/bm25.py`). Reciprocal Rank Fusion adds `1 / (60 + rank)` for each list a chunk appears in. The top 5 chunks go to the generator. An earlier `hybrid` mode used PostgreSQL keyword search instead of BM25. Its `plainto_tsquery` requires every query word to match, and matched only 2 of 53 development questions, so that mode ranked almost only by meaning.
- **2. Generate** (`src/generation/rag.py`): `ask()` sends the question and the chunks to the configured LLM; the hosted demo uses Azure OpenAI (GPT-5.4 mini). The answer is validated with Pydantic and cites `[doc_name, page_number, quote]`. It refuses when the chunks don't answer the question.

### Offline evaluation

- **Benchmark questions** (`data/`): Two separate sets. `data/retrieval_eval.jsonl` holds the search questions: 53 development and 25 held-out test. `data/generation_eval.jsonl` holds 20 answer questions, 5 of them traps that the policies can't answer.
- **Score retrieval** (`src/evals/retrieval_eval.py`): Scores each search method's ranking with no LLM call. The guardrails and the generator aren't involved. Every run is logged to `results/retrieval_runs.jsonl`, and its per-question rankings to `results/runs/`.
- **Grade answers** (`src/evals/generation_eval.py`): Runs the 20 answer questions through `ask()`, checks each answer's citations in code, and compares an LLM judge with human grades (`data/generation_grades.jsonl`).

## Limits

**One good refusal isn't a refusal rate.** I asked the demo for a house-insurance deductible. The collection has no house-insurance policy, and the demo correctly refused to give a number instead of quoting another policy. That is one observation, not a measured refusal rate.

**The deployed chat's answer quality isn't measured.** I reran the 20-question answer evaluation with Azure OpenAI, calling the pipeline directly rather than the deployed service. Citing the right policy stayed at 14 of 15, but answering or refusing correctly fell from 18 of 20 to 16 of 20. The model and the environment changed together, so I can't say why.

**The answer tests are small, and all questions are synthetic.** The answer evaluation used 20 questions, so only large differences are measurable. The search questions now include two-chunk and comparison questions, but an LLM wrote or rewrote every one of them, so real customer wording may differ.

**Each question stands alone.** The API takes a single question with no chat history, so a follow-up such as "and for Topp?" loses its context. Follow-up questions are neither supported nor tested.

**When is a cited answer enough?** A question one policy answers, a comparison between policies, and a question the collection can't answer need different checks. The demo doesn't show when an insurer should rely on an answer or hand the question to a person.

## Quickstart

See [Run the prototype locally](docs/quickstart.md). The policy PDFs aren't stored in the repository; the quickstart links to Fremtind's published copies. Four of them still match the files behind the published scores; the travel policy has since been updated.
