# Deploy the prototype

This guide records how the Azure demo is configured, deployed, and checked. Run its commands from the repository root. See the [local quickstart](quickstart.md) for a local setup and links to the original policy PDFs. The [Azure answer evaluation](reports/answer-evaluation.md#azure-openai-answer-evaluation) is separate from the deployment smoke tests.

## Azure deployment

The API runs in Azure Container Apps in Sweden Central and scales to zero when idle. Azure OpenAI runs `gpt-5.4-mini` on DataZoneStandard; the app calls it with managed identity. Neon Postgres serves the existing pgvector embeddings from Frankfurt, and Gemini embeds search queries. Use fictional questions for the demo; search text is sent to Gemini, and `/feedback` stores the submitted question and answer in Neon.

To deploy, sign in with `az login` and select your subscription. Copy `infra/azure/terraform.tfvars.example` to the git-ignored `infra/azure/terraform.tfvars`, fill in the variables, and pin `image_tag` to a successful CI commit. Keep the variables and Terraform state private: both can hold secrets. Then run `terraform -chdir=infra/azure init`, `validate`, `plan`, and `apply` (use the same `-chdir` for each command). `terraform -chdir=infra/azure output -raw url` gives the base URL. On your phone, open `/docs` and use Authorize to enter the API key.

The deployed demo requires an API key for `/ask`, `/ask/agent`, and `/feedback`. It allows 10 paid requests per day across all keys. The $5 monthly Azure budget sends alerts; it does not cap spending. The first post-deploy `/health` request took 10.6 seconds; one authenticated question took 6.2 seconds through `/ask` and 9.8 seconds through `/ask/agent` (four recorded tool calls). These are individual observations, not latency benchmarks.

The phone smoke test passed: an authenticated `/ask` request returned an answer with citations. That test did not assess answer correctness.

For a hardened deployment, initialize the schema once as its owner (`python -m src.ingestion.db` with the owner connection). Create a separate, non-owner Postgres login without elevated role memberships, and run `infra/azure/runtime-grants.sql` as the owner with `psql -v ON_ERROR_STOP=1 -v runtime_role=ROLE`. Set `database_url` to the runtime login's connection string and pin an image that supports `API_REQUIRE_KEY=1` and `API_INIT_SCHEMA=0`. Do not switch the live database credential while running an older image that performs schema writes at startup.

## Automatic releases

A push to `main` runs the tests. If the container inputs changed, the workflow publishes the image and deploys its digest unless a newer push changed those inputs again. Documentation-only pushes and pull requests don't deploy. GitHub Actions uses OIDC with a managed identity scoped to the API app. For initial setup, apply Terraform as an Azure operator and set the repository variables `AZURE_DEPLOY_CLIENT_ID` (from the `github_deploy_client_id` Terraform output), `AZURE_TENANT_ID`, and `AZURE_SUBSCRIPTION_ID`. These are IDs, not credentials. The workflow checks the live revision, `/health`, and that unauthenticated `/ask` returns 401 without calling a model.

Terraform manages the app configuration but ignores image changes after creation. To roll back an image, use `az containerapp update --resource-group rag-insurance --name rag-insurance-api --container-name api --image IMAGE` with a previously verified digest, then repeat the smoke checks. A later green push to `main` will deploy again; revert the offending code to make the rollback stick.

## Checks on every push

CI runs the unit tests, then a quality gate (`python -m src.evals.ci_gate --retrieval`) that compares three things with `results/ci_baseline.json`, with no API call:

- the guardrail rules on the 62 guardrail items, item by item;
- the output checks on the saved answers of an earlier answer run;
- search on the 125 `dev2` questions with `vector` and `hybrid_bm25`. A Postgres service with pgvector is loaded from `data/ci_chunks.jsonl` (the default chunks and their vectors, 1.9 MB), and the question vectors come from `data/query_embeddings.jsonl`. nDCG@5 and two-chunk all@5 may move by at most 0.005, because the vector index is approximate.

Any other change fails the build. To accept an intended change, run `python -m src.evals.ci_gate --retrieval --update` and commit the new baseline, so the new numbers show up in review. The policy PDFs aren't in the repo, so CI can't re-cut the chunks: if the chunking code changes, run the gate locally, where it fails until you export a new fixture (`python -m src.evals.ci_fixture export` on a database with the new chunks) and commit it.

After a deploy, `python -m src.evals.deploy_check` asks the live chat route 6 fixed questions: 2 must be answered with a verified citation, 2 harmful questions and 1 injection and 1 off-topic question must be blocked by the expected check. It uses the `CI_API_KEY` repository secret, which Terraform generates (`gh secret set CI_API_KEY --body "$(terraform output -raw ci_api_key)"`). That key doesn't count toward the daily limit and is logged with `"source": "ci"`. Each run costs about $0.02. Without the secret, the step is skipped with a warning.

## Monitoring

The API writes one JSON record per question to the Container Apps console log (`ask_request` in `src/api/metrics.py`). It holds the outcome, the error type when a question fails (the exception class, never its message), which check blocked the question, guard errors, the time of each phase, tokens and estimated cost, but never the question or the answer. In the Log Analytics workspace, the saved query "Questions per day" (category `rag-insurance`) sums them per day.

Terraform also sets 4 alert rules, which email `alert_email`. Each runs every 15 minutes over the last hour and leaves out the CI checks:

| Alert | Fires when |
| :--- | :--- |
| `errors` | 3 or more questions failed or were cut off |
| `slow` | the median answer time is over 15 seconds (at least 3 answers) |
| `guard-errors` | Content Safety or the classifier failed 3 or more times. A failed check lets the question through, so this would otherwise go unnoticed |
| `block-spike` | more than half of at least 6 questions were blocked: an attack or a broken check |

The thresholds are set for a demo with a few questions a day, not tuned on traffic. The rules cost about $0.50 a month each.

## Mobile chat

Open `/chat` on the API host. Enter the same demo API key used on `/docs`, then ask a fictional question. The page shows progress updates while you wait for the checked answer and citations. The key and conversation are kept only in page memory; locking or reloading clears them. The page does not send conversation history with subsequent questions.

You can add the page to your home screen in browsers that support it. It still needs a network connection.