# Run the prototype locally

The policy PDFs aren't stored in this repository. Fremtind publishes them: download each one below and save it in `data/policies/` under the file name shown. Run the commands from the repository root.

| Save as | Policy | Download | SHA-256 (start) |
| :--- | :--- | :--- | :--- |
| `fremtind_innbo_standard.pdf` | Home contents, Standard | [Vilkar_Standard_Innbo.pdf](https://dokument.fremtind.no/vilkar/fremtind/pm/eiendom/Vilkar_Standard_Innbo.pdf) | `eddc6ba67d46` |
| `fremtind_innbo_topp.pdf` | Home contents, Topp | [Vilkar_Topp_Innbo.pdf](https://dokument.fremtind.no/vilkar/fremtind/pm/eiendom/Vilkar_Topp_Innbo.pdf) | `d051745eb189` |
| `fremtind_bil_ansvar.pdf` | Car, liability | [Vilkar_ansvar_bil.pdf](https://dokument.fremtind.no/vilkar/fremtind/pm/mobilitet/Vilkar_ansvar_bil.pdf) | `0e36f6bf5b48` |
| `fremtind_bil_kasko.pdf` | Car, comprehensive | [Vilkar_Kasko_Bil.pdf](https://dokument.fremtind.no/vilkar/fremtind/pm/mobilitet/Vilkar_Kasko_Bil.pdf) | `63a859a5de71` |
| `fremtind_reise.pdf` | Travel | [Reise_PM.pdf](https://dokument.fremtind.no/vilkar/fremtind/pm/reise/Reise_PM.pdf) | `c8fec09fbb39` (used); download differs |

On 6 December 2026, the first four downloads matched the files behind the published scores byte for byte (`sha256sum data/policies/*.pdf`). The travel policy has since been replaced by a newer version, so scores on travel questions may differ. Fremtind can update any of these files; a changed hash means the saved scores may not reproduce. You can also use your own Norwegian policy PDFs, but the saved questions were written for these five.

## Quickstart

Before you begin, make sure you have:

- Docker with Compose
- Python 3.10 or later
- A Gemini API key (embeddings), plus a key for each other provider you choose
- The five policy PDFs above, or your own Norwegian policy PDFs

To get your first answer in the chat:

1. Start Postgres:

   ```bash
   docker compose up -d
   ```

1. Create a virtual environment and install the dependencies:

   ```bash
   python3 -m venv venv && source venv/bin/activate
   pip install -r requirements.txt
   ```

1. Copy the example settings to `.env` in the repository root:

   ```bash
   cp .env.example .env
   ```

   In `.env`, set `GEMINI_API_KEY` and `OPENAI_API_KEY`. The example configures the local OpenAI models: `gpt-5-mini` for answers and `gpt-5-nano` for judging and simulation. The recorded Azure run used a different model. Add `ANTHROPIC_API_KEY` if you use Anthropic. To change providers or models, see [Choose providers and models](#choose-providers-and-models).

1. Copy your PDF files into `data/policies/`, then ingest them:

   Ingestion sends new passage text to Gemini for embeddings and can incur charges. Asking a question in the chat calls Gemini to embed it and calls the configured model to generate an answer. Use fictional questions without personal details.

   ```bash
   python -m src.ingestion.ingest
   ```

1. Confirm that the `chunks` table has rows:

   ```bash
   python -m src.ops.data status
   ```

1. Start the API:

   ```bash
   uvicorn src.api.app:app --reload
   ```

1. Open `http://localhost:8000/chat`. Enter one of the keys in `API_KEYS` in the unlock field. If `API_KEYS` is empty and `API_REQUIRE_KEY` isn't set to `1`, enter any nonempty text: the local server doesn't require a key in that configuration, but the chat form still does. Don't paste a model provider key into this field.

1. Ask a fictional question you can answer from one of your PDFs. Check that the answer cites the policy and page you expected. To check just the server and database connection, open `http://localhost:8000/health` and look for `{"status":"ok"}`.

## Optional evaluations

The evaluation scripts call the pipeline directly. You don't need to run the API for either evaluation:

1. To score retrieval on the committed questions, run:

   ```bash
   python -m src.evals.retrieval_eval run --mode hybrid_bm25 --wording reworded
   ```

   This run doesn't generate answers. It reuses the saved query embeddings when the question text, embedding model, and dimensions match. Cache misses call Gemini and can incur charges. The questions were written for the original five policy PDFs listed in `data/retrieval_eval.jsonl`. With other PDFs, a useful result can still score zero if it doesn't match the original answer key. Run `python -m src.evals.retrieval_eval answers` to see which expected answer sentences are missing.

1. To run the [answer evaluation](reports/answer-evaluation.md#answer-evaluation-step-6), use the commands below. Embedding uncached questions can incur charges, as can generating and judging answers. In the recorded 20-question run, estimated model costs were about $0.03 for generation and $0.01 for judging. These are historical estimates, not prices for a new run:

   ```bash
   python -m src.evals.generation_eval embed
   python -m src.evals.generation_eval run
   python -m src.evals.generation_eval judge
   ```


## Choose providers and models

The generator, the judge, and the simulator can each use Gemini, OpenAI, or Anthropic. Set these variables in `.env`:

| Variable | Purpose |
| :--- | :--- |
| `LLM_PROVIDER`, `LLM_MODEL` | Answer generation. If unset, the provider is `openai` and the model is the provider default in `src/llm.py`. |
| `JUDGE_PROVIDER`, `JUDGE_MODEL` | LLM judge that scores answers. |
| `SIM_PROVIDER`, `SIM_MODEL` | Simulator that writes the eval questions and plays the simulated users. |
| `LLM_EFFORT`, `JUDGE_EFFORT`, `SIM_EFFORT` | Reasoning effort per role: `minimal`, `low`, `medium`, `high`, or `default` (the provider's own default). The defaults are `low` for the generator and the simulator and `default` for the judge. |

If you leave a role's provider unset, it falls back to `LLM_PROVIDER`. The model falls back to `LLM_MODEL` only when the provider is the same, otherwise to the provider default in `src/llm.py`.

The docstring of `src/llm.py` lists suggested models and marks which ones the smoke test has run. Use a judge from a different provider than the generator to avoid self-preference bias when you can. The answer evaluation here uses `gpt-5-nano` to judge `gpt-5-mini`: the same provider, a different model, because the Gemini key had no credit. `run_eval` and `simulate_users` refuse to start when any two of the three roles (generator, judge, simulator) use the same provider and model. To allow it on purpose, set `ALLOW_SAME_MODELS=1`. Embeddings always use Gemini, so a Gemini API key is required in every setup.

The effort setting maps to `reasoning.effort` for OpenAI reasoning models (`gpt-5*`, `o*`), to `thinking_level` for Gemini and to `output_config.effort` for Anthropic, where `minimal` becomes `low`. `gpt-4*` models ignore it. A lower effort cuts latency and cost, and it can lower answer quality, so keep the judge at `default` unless you have measured the effect.

## Build the data

Run these commands from the repository root with the virtual environment active.

### Build

After you change the PDFs or the chunking, run:

```bash
python -m src.ingestion.ingest           # replace all chunks
python -m src.evals.retrieval_eval answers  # answer sentences still found?
```

The ingest computes all embeddings before it replaces the table, and it reuses the stored vector of any chunk whose text didn't change. The retrieval questions in `data/retrieval_eval.jsonl` are committed: don't regenerate them, because later runs compare with earlier ones on the same questions.

If you change `EMBED_MODEL` without changing `EMBED_DIM`, clear the old chunks before ingesting again. Otherwise, ingestion can reuse vectors from the old model for unchanged passages. This deletes all indexed passages from the database in `DATABASE_URL`. Confirm you're using your local database, then run:

```bash
python -m src.ops.data reset chunks
python -m src.ingestion.ingest
```

If you change `EMBED_DIM`, see [Start over](#start-over) instead: clearing rows doesn't change the vector column type.

The old end-to-end evaluation has its own questions. Before deleting the old set, configure distinct provider/model combinations for the generator, judge, and simulator. With `.env.example`, the judge and simulator share `gpt-5-nano`, so set `SIM_MODEL` to a different model from both before continuing. Without that change, the runner rejects the config. Back up `data/eval_set.json` if you want to keep the old questions. To replace them, run:

```bash
python -m src.ops.data reset eval_set
python -m src.evals.run_eval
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

## More about the system

- [Architecture](../README.md#architecture)
- [Deploy the prototype on Azure](deployment.md)