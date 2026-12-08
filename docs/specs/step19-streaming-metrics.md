# Step 19: safe progress streaming and request metrics

Status: deployed. Hosted smoke tests and console metrics were verified. A paired latency benchmark is pending.

Use this spec to integrate `/ask/stream`, verify the safety boundary, and interpret request logs. The stream shows progress while a request runs. It does not make the fully checked answer arrive sooner, and it never streams model tokens or partial answers.

## API contract

`POST /ask/stream` accepts the same JSON body (`question`, optional `mode` and `top_k`), API key, per-key rate limit, and shared daily limit as `POST /ask`. A submission goes through the existing quota dependency once. Authentication, request validation, and quota errors return ordinary HTTP errors before the stream opens.

After admission, the server returns `text/event-stream` with `Cache-Control: no-store` and `X-Accel-Buffering: no`. Each event has JSON in its `data` field:

| Event | Data | When |
| :--- | :--- | :--- |
| `progress` | `{"stage":"accepted"}`, then `search`, `generation`, or `validation` | After admission and before each stage the request reaches. No question, model text, or retrieval content. |
| `done` | The same response fields as `/ask`, including the checked answer and citations | After all applicable output checks, or immediately after an input block. |
| `error` | `{"message":"Unable to answer the question."}` | If processing fails after the HTTP 200 stream opens. No exception details. |

Both endpoints share the same retrieval, generation, and guardrail pipeline. An input block returns a fixed refusal with no search or answer generation. The optional input classifier can make its own model call. A prompt leak, failed language check, or failed citation check replaces generated output with a fixed refusal and removes its citations. On a coverage refusal, the citation check does not apply and the API strips any unverified citations. Both routes enforce the checks even when `GUARDRAILS=0`; offline RAG and `/ask/agent` keep their existing guardrail behavior. The API omits the input question and classifier free-text reason from guard metadata.

`/chat` sends one same-origin POST per submission, renders fixed progress messages, and displays the answer and citations as text only after `done`. It handles 401, 429, stream errors, and a stream that closes without `done`. It does not reconnect, fall back to `/ask`, or automatically retry. Closing the page or locking chat aborts the browser request but cannot undo quota or generation already in flight.

## Request metrics

For a deployed app, inspect `ask_request` JSON records in the app console. The metrics don’t require database changes. For the phone observation, see [Hosted acceptance](#hosted-acceptance).

Uvicorn emits one JSON `ask_request` record at INFO per POST to `/ask` or `/ask/stream`, including rejected and failed requests. Keep the INFO console sink enabled in deployed revisions. No metrics table, migration, or additional database grant is needed. Keep `API_INIT_SCHEMA=0` and use the restricted runtime login with the existing grants in [runtime-grants.sql](../../infra/azure/runtime-grants.sql).

- **Work:** `input_guard_ms`, `search_ms` (including query embedding if used), `generation_ms` (including model response parsing), and `validation_ms` (output guards). A phase that never ran is `null`.
- **Response:** `first_progress_ms` and `first_visible_answer_ms` measure elapsed time from server receipt through the first progress frame and final answer or refusal payload, respectively. These are application send times, not browser paint times. `first_progress_ms` is `null` for `/ask`. No answer payload means `first_visible_answer_ms` is `null`. `total_ms` spans the server request, including admission and response sends, not cold-start queueing or network latency outside the app.
- **Outcome:** Records include endpoint, HTTP status, and outcome. A stream can have HTTP 200 and outcome `error`; use the outcome, not HTTP status alone. An unfinished response is `incomplete`.
- **Usage:** Records include the generator's configured provider, model, effort, and available token counts, plus `estimated_generation_cost_usd`. Optional classifier usage and its estimate are separate. `null` means no usage or price is available, not zero cost. [The static price table](../../src/pricing.py) estimates uncached generation, not actual billed cost; it excludes embeddings, retries, and infrastructure.
- **Privacy:** The records contain no question, answer, citation text, IP address, request headers, keys, raw exception, or other free-text request data. This does not change `/feedback`, which deliberately stores feedback content, or the host's separate access logs.

To inspect a restricted export of the app console as JSON, run:

```bash
jq -R 'sub("^[^{]*"; "") | fromjson? | select(.event == "ask_request")' app.log
```

Use `app.log` for the console export. Group by endpoint and model, count outcomes, and compare total and first-visible-answer latency separately from first-progress latency. Exclude `null` values from latency summaries and report the number of cost estimates alongside their sum. Do not treat estimates as a bill.

## Verify locally

Run the local checks with the repository virtual environment and Node.js. They use test doubles at the retrieval, quota-store, and model boundaries rather than cloud credentials:

```bash
GEMINI_API_KEY=dummy venv/bin/python -m pytest -q
node --check src/api/chat/assets/chat.js
node tests/chat_stream.cjs
```

The Python suite includes a loopback Uvicorn HTTP smoke test. It verifies that progress reaches the client while generation and output checks are still gated, that only `done` delivers answer text and citations, and that the two send timings are distinct. Additional tests cover the shared limits, blocked and refused results, error sanitization, missing price data, and privacy. The Node test exercises fragmented events, safe rendering, loading, abort, and no automatic retry.

## Hosted acceptance

Before rollout, keep the restricted Neon login and API-key requirement. Deploy API and chat from the same revision, retain the existing quota grants, and confirm the ingress does not buffer the event stream or terminate it during expected model latency. Verify console log collection and restrict access and retention. No schema or infrastructure changes are part of Step 19.

The hosted stream rejected an unauthenticated request with HTTP 401. A house-insurance question reached the client as a refusal after fixed progress events, and the corresponding content-free metrics were visible in Azure logs. A later live contents-policy smoke test returned the first progress event in 0.53 seconds and the checked answer in 7.11 seconds, with two citations. These are individual observations, not representative latencies or proof that the full answer arrived sooner. For a paired benchmark, use non-sensitive questions on both endpoints, distinguish warm requests from cold starts, and report first progress separately from the final answer.
