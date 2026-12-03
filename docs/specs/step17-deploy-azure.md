# Step 17: deploy on Azure

Status: approved 2026-12-03.

## Goal

Run the API and the agent in the cloud, so they can be used from a phone, with the parts a real deploy needs: infrastructure as code, a model served from the same cloud, no model key in the cloud, an API key, limits on use and cost, and a check that the deployed answers are as good as the local ones.

## Non-goals

- Continuous deployment (step 18). Here, a new image goes live with `terraform apply`.
- Streaming (step 19) and a chat page (step 20).
- AWS Bedrock or a second cloud.
- New embeddings. Search keeps the Gemini embeddings, so the scores of steps 0 to 7 stay valid.
- High availability: one region, one replica at most.

## Design

What runs where:

- **API:** Azure Container Apps, region `swedencentral`, 0 to 1 replicas (0.5 vCPU, 1 GiB). The image is built from a `Dockerfile` and stored in GitHub Container Registry.
- **Answers:** Azure OpenAI in the same region, a `gpt-5-mini` deployment. A new `azure` provider in `src/llm.py` uses the OpenAI client with the Azure v1 endpoint, so `ask()` and the agent work unchanged. The app logs in with its managed identity: no model key exists in the cloud.
- **Data:** Postgres with pgvector on Neon (free plan, EU region). The `chunks` table is copied from the local database with `pg_dump`, without new embeddings.
- **Infrastructure:** Terraform in `infra/azure/`: resource group, log workspace, Container Apps environment and app, Azure OpenAI account and deployment, role assignments, and a budget alert. The state and the variable file with secrets stay local and git-ignored.

API changes (`src/api/app.py`):

- `X-API-Key` header on `/ask`, `/ask/agent` and `/feedback`, checked against `API_KEYS`. `/health` stays open. Without `API_KEYS`, as on a laptop, there is no check.
- `RATE_PER_MINUTE` requests per key (default 10) and `DAILY_LIMIT` paid requests per day for all keys together (default 100, counted in Postgres). Past either, the API answers 429.
- `POST /ask/agent`: the step 15 agent, with its tool calls in the response.
- `/docs` and `GET /` say that the service is not affiliated with Fremtind and that answers may be wrong.

## Evaluation

- Unit tests, no API call: 401 without a key, 429 past each limit, `/ask/agent` returns the tool calls, the `azure` provider uses the Responses API like `openai`.
- The retrieval evaluation (no LLM call) on Neon gives the same scores as on the local database.
- The answer evaluation (20 questions) with `LLM_PROVIDER=azure`: the code checks against step 11, and human grades carried where the facts are the same.
- From the public URL: 401 and 200 on `/ask`, an answer on `/ask/agent`, the cold start time, and one question asked from a phone.

## Known flaws

- The per-minute limit is kept in memory, so it resets when the app restarts or scales to zero.
- The Terraform state is local. A second machine can't apply without it.
- Question embeddings still go to the Gemini free tier, where Google may use the data.
- `/feedback` stores the question and answer text in Postgres.

## Cost

- Container Apps and the log workspace stay inside the monthly free grants at light use. Neon is free.
- Azure OpenAI: about $0.0016 per `/ask` answer and $0.0023 per agent answer. With `DAILY_LIMIT=100`, at most about $0.25 a day.
- One answer evaluation run: about $0.03.
- A budget alert emails at $5 a month.
- Azure OpenAI needs a Pay-As-You-Go subscription: free trials get no model quota. The $200 starting credit still pays.

## Acceptance criteria

1. Unit tests for the API key, the limits, `/ask/agent` and the `azure` provider. No API call.
1. `terraform validate` and `terraform plan` are clean; `terraform apply` brings up a working URL.
1. The retrieval scores on Neon equal the local ones.
1. One logged answer evaluation run on Azure OpenAI, with its checks against step 11.
1. A README section: what runs where, how to deploy, security, cost, cold start and the Azure evaluation result.
