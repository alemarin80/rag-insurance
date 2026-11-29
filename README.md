# Norwegian insurance policy RAG and evaluation

This repository shows how to build and evaluate a retrieval-augmented generation (RAG) pipeline over Norwegian insurance policy terms (*forsikringsvilkår*) without an orchestration framework. It is for engineers who want a small, readable example of hybrid retrieval, citation-grounded answers, and automated evaluation. After the Quickstart, you can ask policy questions through an API and score the answers with a simulated user and a judge based on a large language model (LLM).

This repository doesn't include a web UI, authentication, or the policy PDFs.

## Architecture

The pipeline has four parts:

- **Storage and retrieval** (`src/ingestion/`, `src/retrieval/`): PostgreSQL 16 with `pgvector` stores 768-dimension `gemini-embedding-2-preview` embeddings in an HNSW (Hierarchical Navigable Small World) index. A GIN (Generalized Inverted Index) over `to_tsvector('norwegian', ...)` provides PostgreSQL keyword search. `hybrid` merges the vector and keyword result lists with Reciprocal Rank Fusion (RRF). BM25 (`src/retrieval/bm25.py`) is a separate word search in memory, used so far only by the retrieval evaluation.
- **Grounded generation** (`src/generation/rag.py`): `ask()` retrieves the top chunks, then the configured LLM returns a Pydantic-validated answer with `[doc_name, page_number, quote]` citations. It refuses when the retrieved excerpts don't answer the question.
- **Automated evaluation** (`src/evals/run_eval.py`): A question simulator generates a fixed Norwegian question set in `data/eval_set.json`. The set covers exact clause lookups, informal customer scenarios, exclusion edge cases, and unanswerable trap questions. An LLM judge scores faithfulness and relevance, and every run is logged to the `eval_logs` table. A second script, `src/evals/simulate_users.py` (`python -m src.evals.simulate_users`), plays three simulated policyholders in two-turn conversations through `ask()` and logs their ratings to `user_feedback`.
- **API and feedback** (`src/api/app.py`): A FastAPI service with `/health`, `/ask`, and `/feedback`. `/feedback` stores thumbs-up or thumbs-down ratings in the `user_feedback` table. The `source` column marks each row as `real` (from the API) or `simulated` (from `simulate_users`).

![System flow. Top row: policy PDFs are ingested into Postgres, which the ask() pipeline searches to retrieve chunks and generate an answer. Blue row: simulation and evaluation scripts. Orange row: real use through the FastAPI service.](docs/flowchart.svg)

The top row is the pipeline. The blue row is the simulation and evaluation scripts and the tables they write. The orange row is real use through the API. The two `user_feedback` boxes are one table: the `source` column tells simulated ratings from real ones.

## Design choices

- **Chunking:** Sentences are added to a chunk until the next one would pass 1,200 characters. The next chunk starts with the last sentences of the previous one, up to 200 characters. A chunk can cross a page break and is cited by its first page. A sentence over 1,200 characters is cut by character count.
- **Hybrid retrieval:** The vector side and the PostgreSQL keyword side each return 30 candidates. RRF scores each chunk as the sum of `1 / (60 + rank)` over both lists, and the top 5 go to the generator.
- **Keyword query:** The keyword side uses `plainto_tsquery`, which requires every query word to match, after stemming and without stop words. On the retrieval questions it matched 2 of 53, so the ranking comes almost only from the vector side (see [Search methods](#search-methods)).
- **No reranker:** The pipeline passes the top 5 chunks straight to the generator.
- **Embeddings:** Always Gemini at 768 dimensions, so the vector index doesn't change when you switch the generator or the judge.

## Choose providers and models

The generator, the judge, and the simulator can each use Gemini, OpenAI, or Anthropic. Set these variables in `.env`:

| Variable | Purpose |
| :--- | :--- |
| `LLM_PROVIDER`, `LLM_MODEL` | Answer generation. If unset, the provider is `openai` and the model is the provider default in `src/llm.py`. |
| `JUDGE_PROVIDER`, `JUDGE_MODEL` | LLM judge that scores answers. |
| `SIM_PROVIDER`, `SIM_MODEL` | Simulator that writes the eval questions and plays the simulated users. |
| `LLM_EFFORT`, `JUDGE_EFFORT`, `SIM_EFFORT` | Reasoning effort per role: `minimal`, `low`, `medium`, `high`, or `default` (the provider's own default). The defaults are `low` for the generator and the simulator and `default` for the judge. |

If you leave a role's provider unset, it falls back to `LLM_PROVIDER`. The model falls back to `LLM_MODEL` only when the provider is the same, otherwise to the provider default in `src/llm.py`.

The docstring of `src/llm.py` lists suggested models and marks which ones the smoke test has run. Use a judge from a different provider than the generator to avoid self-preference bias. `run_eval` and `simulate_users` refuse to start when any two of the three roles (generator, judge, simulator) use the same provider and model. To allow it on purpose, set `ALLOW_SAME_MODELS=1`. Embeddings always use Gemini, so a Gemini API key is required in every setup.

The effort setting maps to `reasoning.effort` for OpenAI reasoning models (`gpt-5*`, `o*`) and to `thinking_level` for Gemini. Anthropic and `gpt-4*` models ignore it. A lower effort cuts latency and cost, and it can lower answer quality, so keep the judge at `default` unless you have measured the effect.

## Quickstart

Before you begin, make sure you have:

- Docker with Compose
- Python 3.10 or later
- A Gemini API key (embeddings), plus a key for each other provider you choose
- Norwegian insurance policy PDFs

To run the pipeline:

1. Start Postgres:

   ```bash
   docker compose up -d
   ```

1. Create a virtual environment and install the dependencies:

   ```bash
   python3 -m venv venv && source venv/bin/activate
   pip install -r requirements.txt
   ```

1. Create a `.env` file in the repository root:

   ```bash
   DATABASE_URL=postgresql://rag:rag@localhost:5432/insurance_rag
   GEMINI_API_KEY=GEMINI_KEY
   OPENAI_API_KEY=OPENAI_KEY
   LLM_PROVIDER=openai
   LLM_MODEL=gpt-5-mini
   JUDGE_PROVIDER=gemini
   JUDGE_MODEL=gemini-4-hydrogen
   SIM_PROVIDER=openai
   SIM_MODEL=gpt-5-nano
   ```

   Replace `GEMINI_KEY` and `OPENAI_KEY` with your API keys. Add `ANTHROPIC_API_KEY` if you use Anthropic.

1. Copy your PDF files into `data/policies/`, then ingest them:

   ```bash
   python -m src.ingestion.ingest
   ```

1. Confirm that the `chunks` table has rows:

   ```bash
   python -m src.ops.data status
   ```

1. Run the benchmark. It compares `vector` and `hybrid` retrieval and prints a summary line per mode:

   ```bash
   python -m src.evals.run_eval
   ```

1. Optional: start the API. Skip this step if you only run evals, because `run_eval` calls the pipeline directly:

   ```bash
   uvicorn src.api.app:app --reload
   ```

1. Optional: confirm that the API is up. The response is `{"status":"ok"}`:

   ```bash
   curl http://localhost:8000/health
   ```

## Build the data

Run these commands from the repository root with the virtual environment active.

### Build

After you change the PDFs, the chunk size or `EMBED_MODEL`, run:

```bash
python -m src.ingestion.ingest               # replace all chunks
python -m src.ops.data reset eval_set --yes  # old questions are stale
python -m src.evals.run_eval                 # new questions and benchmark
```

### Check

To see row counts, chunks per PDF and whether the eval set exists, run:

```bash
python -m src.ops.data status
```

### Reset

`reset` only deletes and asks for confirmation (`--yes` skips it). Choose a command:

| Command | Deletes |
| :--- | :--- |
| `python -m src.ops.data reset chunks` | All chunks |
| `python -m src.ops.data reset eval_logs` | All eval runs |
| `python -m src.ops.data reset user_feedback` | Simulated feedback |
| `python -m src.ops.data reset user_feedback --include-real` | All feedback |
| `python -m src.ops.data reset eval_set` | `data/eval_set.json` |
| `python -m src.ops.data reset chunks eval_logs eval_set` | All three |

### Start over

After you change `EMBED_DIM`, run these commands, then [Build](#build). They delete the whole database, including real feedback:

```bash
docker compose down -v
docker compose up -d
```

## Test your setup

Run the unit tests. They don't call any LLM API, but the code creates a Gemini client when it loads, so `GEMINI_API_KEY` must be set. Any value works for the unit tests. GitHub Actions runs the same command on every push (`.github/workflows/ci.yml`):

```bash
GEMINI_API_KEY=dummy python -m pytest -v
```

To check that each provider and model works, run the live smoke test. It costs a few cents. Add `--e2e` to include one full RAG question with judging:

```bash
python -m tests.smoke_llm --e2e
```

## Improving retrieval

The goal is the process: change one thing, measure it, and write down what the measurement can't tell. Evaluation flaws are fixed in a new scorer version, and numbers are compared only within one version. The `test` questions stay unscored until the final comparison. For the order of work, see the [plan](docs/plan.md).

A retrieved chunk is correct if it contains the question's answer sentence, whichever document it comes from (scorer version 2, see the [spec](docs/specs/step0-retrieval-eval.md)).

### Search methods

The project has two different word searches. BM25 doesn't use the PostgreSQL keyword search.

| Method | How it searches | Used in |
| :--- | :--- | :--- |
| `vector` | By meaning: cosine similarity of the question and chunk embeddings | `--mode vector`, the API |
| `hybrid` | `vector` plus PostgreSQL keyword search (`plainto_tsquery`), merged with RRF. A chunk matches the keyword side only if it contains every word of the question, after stemming and without stop words | `--mode hybrid`, the API default, `run_eval` |
| `bm25` | BM25 in memory (`src/retrieval/bm25.py`). Every chunk gets a score for each question word it contains, weighted by how rare the word is | `--mode bm25` only |
| `hybrid_bm25` | `vector` plus `bm25`, merged with RRF: the top 30 chunks of each side, scored `1 / (60 + rank)` per side | `--mode hybrid_bm25` only |

The PostgreSQL keyword search matches almost nothing: 2 of the 53 `dev` questions in the original wording, and 1 in the reworded wording. Today's `hybrid` is therefore close to `vector` alone. It stays as the baseline for `hybrid_bm25` (step 4), which uses BM25 instead.

For example, `q043` asks `Hva er erstatningen for tyveri av sykkel registrert i FG-godkjent sykkelregister?`. Every word is in the chunk, so the keyword search matches. Its reworded version, `Hvor mye får jeg hvis sykkelen min blir stjålet og den står i et godkjent sykkelregister?`, contains words that the chunk doesn't, so the keyword search finds nothing. BM25 still scores the chunk on `sykkel` and `sykkelregister`.

### Results

Many questions repeat the policy text word for word, which flatters word search. Each question that repeats 4 or more words in a row from its source chunk also has a reworded version, with the same answer sentence: 23 of the 53 `dev` questions. "Original" uses the questions as generated, "reworded" uses the reworded version where one exists.

The following table shows scorer version 2 on 53 `dev` questions:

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
- `bm25` (step 1, [spec](docs/specs/step1-bm25.md)) is BM25 word search with Norwegian stemming. On the original wording it leads `vector` on every metric: 16 questions better, 9 worse, nDCG@5 +0.104 (95% interval -0.008 to +0.213). The interval includes 0, so this is no measurable difference, and the copied words favor `bm25`.
- On the reworded wording, `bm25` and `vector` are level: 16 questions better, 13 worse, nDCG@5 +0.024 (95% interval -0.106 to +0.154). `bm25` finds the answer in the top 20 less often (0.887 against 0.943).
- `bm25` and `vector` miss different questions. On the reworded wording each misses 11 in the top 5, but only 4 of them are the same (`q046`, `q064`, `q082`, `q088`). This is the case for combining them in step 4.
- `hybrid_bm25` (step 4, [spec](docs/specs/step4-hybrid-bm25.md)) against today's `hybrid`, on nDCG@5:
  - Original wording: 13 questions better, 2 worse, +0.105 (95% interval +0.036 to +0.178). This is the first measurable gain, but the copied words help the BM25 side.
  - Reworded wording: 14 better (for example `q007`, `q043`, `q090`), 5 worse (`q009`, `q029`, `q035`, `q060`, `q072`), +0.067 (95% interval -0.021 to +0.156). No measurable difference.
  - Against `vector` and `bm25` alone on the reworded wording, it's ahead too (+0.067 and +0.043), but neither difference is measurable.
- Fusion found fewer extra answers than the different misses promised: `hybrid_bm25` still misses 9 reworded questions in the top 5, against 11 for each side alone.

### Table-aware extraction (step 2a)

The policies list what is covered and what isn't in two-column tables (`Omfattes` / `Omfattes ikke`). PyMuPDF's `get_text()` wrote the right column into the middle of the left one, so a chunk couldn't tell covered from excluded items. All 118 tables are now written as `Omfattes: ... Omfattes ikke: ...` ([spec](docs/specs/step2a-table-extraction.md)). The chunking didn't change: still 209 chunks.

The following table shows nDCG@5 on 53 `dev` questions, before and after:

| Method | Original wording | Reworded wording |
| :--- | :--- | :--- |
| `vector` | 0.726 to 0.699 | 0.662 to 0.622 |
| `hybrid` | 0.737 to 0.710 | 0.662 to 0.622 |
| `bm25` | 0.830 to 0.822 | 0.686 to 0.696 |
| `hybrid_bm25` | 0.842 to 0.820 | 0.728 to 0.697 |

None of the 8 differences is measurable: every 95% interval includes 0. Retrieval scoring can't show the gain, because the answer sentence was in the chunk before too, only next to items from the other column. The gain should show in the answers, which step 6 measures.

### Sentence chunking (step 2b)

Before this step, 136 of 209 chunks were cut at exactly 1,200 characters, often mid-word, and 21 were page tails under 300 characters. Now the pages of each PDF are joined and cut at sentence ends ([spec](docs/specs/step2b-sentence-chunking.md)). The size limit stays 1,200 characters.

| | Before | After |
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

### Identical chunks stored once (step 3)

Before this step, 183 rows held 166 different texts. The two car policies, the two home contents policies and a car and a home policy shared 16 texts word for word, and 2 more pairs differed only in the list mark (`•` or `·`). Now each text is stored once, with every place it comes from in a `sources` column ([spec](docs/specs/step3-duplicate-chunks.md)). The row keeps `doc_name` and `page_number` of the first source, in the order the PDFs are read. Search results and the `/ask` response list all sources.

| | Before | After |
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

### What changed since the pilot

The [pilot](docs/reports/step0-results.md) marked results by page and showed `hybrid` ahead. Part of that lead came from identical chunks that tie and appear in arbitrary order. Pages that answered a question could also be marked wrong. Version 2 marks by text, so identical chunks always get the same mark. It also drops questions made from the same text and questions their source text can't answer.

### Known flaws

- Some questions don't name the insurance, and policies give different amounts. Only the source policy's sentence counts. For example, `q064` and `q088` ask about the same theft limit, and the correct amount differs between two home policies.
- The same sentence with a small difference in wording counts as wrong.
- An AI assistant picked the answer sentences and checked most `test` questions. The `dev` questions aren't hand-checked.
- The questions come from the policy text, so real questions are probably harder. An AI assistant wrote the reworded questions, so they aren't real user questions either.
- With 53 questions, only large differences are measurable.
- Source chunks were picked with a fixed seed, evenly across the 5 PDFs, but without a minimum length. Some were page tails that answer nothing; 4 such questions were dropped.

### Run it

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

Replace `RUN_ID` with the ID that an earlier run printed. `run` needs committed code.

## Old end-to-end evaluation

`python -m src.evals.run_eval` scores whole answers, not search alone. A simulator LLM wrote 18 questions in `data/eval_set.json`: 15 from randomly drawn chunks and 3 trap questions that the policies don't answer. For each retrieval mode, the generator answers from the top 5 chunks, and a judge LLM scores faithfulness and relevance. Results, latency and tokens go to the `eval_logs` table. Step 6 of the [plan](docs/plan.md) replaces it.

| Mode | Recall@5 | Faithfulness | Relevance | Average latency |
| :--- | :---: | :---: | :---: | :---: |
| `vector` | 0.80 | 0.99 | 0.98 | 15,988 ms |
| `hybrid` (RRF) | 0.80 | 0.97 | 0.96 | 13,678 ms |

`gpt-5-mini` answered, `gemini-4-hydrogen` judged and `gpt-5-nano` wrote the questions. One question changes Recall@5 by 0.07, so the modes don't differ measurably. At `LLM_EFFORT=low` (now the default), `vector` took 7,542 ms per answer, with about 1,700 input and 550 output tokens. The `hybrid` re-run stopped with a 429 error: the Gemini judge hit its spending cap.

Its flaws:

- The chunks are drawn with `ORDER BY RANDOM()`: no seed, larger PDFs get more questions, and a page tail of a few characters can be drawn. The retrieval evaluation doesn't use this draw.
- Recall@5 counts only the exact source page, the flaw that scorer version 2 fixed.
- 15 answerable questions measure only very large differences.
- The judge has no reference answer, and its scores aren't checked against human grades.

## Next steps

- Follow the [retrieval improvement plan](docs/plan.md).
- Add a streaming endpoint. The answer is structured JSON (`answer`, `citations`, `is_covered_in_context`), so a half-written answer can't be shown as it arrives. One option is to send the retrieved sources first and the final JSON last. Real token streaming needs a prompt that writes the plain answer before the citations.
