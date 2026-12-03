# Step 19: streaming answers and request metrics

Status: draft, waiting for approval.

## Goal

Two things a running service needs and the API doesn't have:

1. **Streaming.** `/ask` returns nothing until the whole answer is written: a median of 6.3 seconds in the step 11 run. `/ask/stream` sends the answer word by word as the model writes it, so the user sees the first words sooner.
2. **Request metrics.** Every `/ask` and `/ask/stream` request logs its tokens, cost and latency, and a report sums them. Today only the evaluation scripts count tokens.

## Non-goals

- Streaming for the agent (step 15) or for Gemini and Anthropic. With those providers, `/ask/stream` sends the whole answer in one event.
- A web UI, WebSockets, authentication or a rate limit.
- Changing `ask()`, the prompt or search.

## Design

`POST /ask/stream` takes the body of `/ask` and returns server-sent events (`text/event-stream`):

| Event | When | Data |
| :--- | :--- | :--- |
| `chunks` | after search | the retrieved chunks' file names and pages |
| `delta` | as the model writes | the next piece of the answer text |
| `done` | at the end | everything `/ask` returns, plus `ttft_ms` |
| `error` | on a failure | the error message |

- A question the input guardrails block gets `done` at once, with no model call, as in `/ask`.
- `src/llm.py` gets `stream_structured()`. For OpenAI it uses `client.responses.stream(text_format=...)`: the model writes the answer as JSON, our code parses the unfinished JSON after each piece (`jiter`, already installed with `openai`) and sends the new characters of the `answer` field. The answer field comes before the citations in the schema, so it streams first.
- The output guardrails need the whole answer, so they run at the end. If one replaces the answer (a prompt leak), `done` carries the replacement and the client must show it instead of the streamed text.

Request metrics: both endpoints write one row per request to a new Postgres table `request_log`: time, endpoint, provider, model, effort, search mode, tokens in and out, cost, search time, total time, time to the first answer text (`ttft_ms`, stream only), guardrail block, error. It stores no question or answer text, so no personal data is logged. The price table moves from `generation_eval.py` to `src/llm.py`.

`python -m src.api.metrics report` prints, per endpoint and model: requests, errors, blocks, median and p95 total time and time to first text, search time, tokens and cost per request, and total cost.

## Evaluation

`python -m src.api.metrics probe` sends the 15 answerable questions of the answer evaluation to `/ask` and to `/ask/stream` on a running server, in turns, and the report compares them:

- Time until the first answer text: `ttft_ms` for the stream, total time for `/ask`.
- Total time of both, to show that streaming doesn't make the whole answer slower.
- The streamed answer equals the answer in `done`, for every question.

## Known flaws

- 15 questions, one run each, on one laptop with a remote model. Latency varies from call to call; the medians show only large differences.
- With streaming, the user reads the answer before the output checks run.
- The time to first text includes the model's reasoning at `LLM_EFFORT=low`, which streams nothing.

## Cost

30 `gpt-5-mini` answers at about $0.0016 each: about $0.05. The question embeddings use Gemini on the free tier.

## Acceptance criteria

1. Unit tests with a fake OpenAI stream, no API call: the deltas join to the final answer, including quotes and line breaks in the text; the events come in order; a blocked question makes no model call; each request writes one `request_log` row with its cost.
1. One probe run, logged, and its report.
1. A README section: time to first text against `/ask`, total time, cost per request, and how to read the report.
