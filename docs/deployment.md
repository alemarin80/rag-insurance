# Deploy the prototype

This guide records how the Azure demo is configured, deployed, and checked. Run its commands from the repository root. See the [local quickstart](quickstart.md) for a local setup and links to the original policy PDFs. The [Azure answer evaluation](reports/answer-evaluation.md#azure-openai-answer-evaluation) is separate from the deployment smoke tests.

## Azure deployment (step 17)

The API runs in Azure Container Apps in Sweden Central and scales to zero when idle. Azure OpenAI runs `gpt-5.4-mini` on DataZoneStandard; the app calls it with managed identity. Neon Postgres serves the existing pgvector embeddings from Frankfurt, and Gemini embeds search queries. Use fictional questions for the demo; search text is sent to Gemini, and `/feedback` stores the submitted question and answer in Neon.

To deploy, sign in with `az login` and select your subscription. Copy `infra/azure/terraform.tfvars.example` to the git-ignored `infra/azure/terraform.tfvars`, fill in the variables, and pin `image_tag` to a successful CI commit. Keep the variables and Terraform state private: both can hold secrets. Then run `terraform -chdir=infra/azure init`, `validate`, `plan`, and `apply` (use the same `-chdir` for each command). `terraform -chdir=infra/azure output -raw url` gives the base URL. On your phone, open `/docs` and use Authorize to enter the API key.

The deployed demo requires an API key for `/ask`, `/ask/agent`, and `/feedback`. It allows 10 paid requests per day across all keys. The $5 monthly Azure budget sends alerts; it does not cap spending. The first post-deploy `/health` request took 10.6 seconds; one authenticated question took 6.2 seconds through `/ask` and 9.8 seconds through `/ask/agent` (four recorded tool calls). These are individual observations, not latency benchmarks.

The phone smoke test passed: an authenticated `/ask` request returned an answer with citations. That test did not assess answer correctness.

For a hardened deployment, initialize the schema once as its owner (`python -m src.ingestion.db` with the owner connection). Create a separate, non-owner Postgres login without elevated role memberships, and run `infra/azure/runtime-grants.sql` as the owner with `psql -v ON_ERROR_STOP=1 -v runtime_role=ROLE`. Set `database_url` to the runtime login's connection string and pin an image that supports `API_REQUIRE_KEY=1` and `API_INIT_SCHEMA=0`. Do not switch the live database credential while running an older image that performs schema writes at startup.

## Automatic releases (step 18)

A push to `main` runs the tests. If the container inputs changed, the workflow publishes the image and deploys its digest unless a newer push changed those inputs again. Documentation-only pushes and pull requests don't deploy. GitHub Actions uses OIDC with a managed identity scoped to the API app. For initial setup, apply Terraform as an Azure operator and set the repository variables `AZURE_DEPLOY_CLIENT_ID` (from the `github_deploy_client_id` Terraform output), `AZURE_TENANT_ID`, and `AZURE_SUBSCRIPTION_ID`. These are IDs, not credentials. The workflow checks the live revision, `/health`, and that unauthenticated `/ask` returns 401 without calling a model.

Terraform manages the app configuration but ignores image changes after creation. To roll back an image, use `az containerapp update --resource-group rag-insurance --name rag-insurance-api --container-name api --image IMAGE` with a previously verified digest, then repeat the smoke checks. A later green push to `main` will deploy again; revert the offending code to make the rollback stick.

## Mobile chat (step 20)

Open `/chat` on the API host. Enter the same demo API key used on `/docs`, then ask a fictional question. The page shows [progress updates](specs/step19-streaming-metrics.md#api-contract) while you wait for the checked answer and citations. The key and conversation are kept only in page memory; locking or reloading clears them. The page does not send conversation history with subsequent questions.

You can add the page to your home screen in browsers that support it. It still needs a network connection.