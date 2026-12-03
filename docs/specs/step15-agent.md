# Step 15: agent

Status: approved 2026-12-03. Done 2026-12-03: run `20261203T113031861510Z-generation`, judge v2. See the README section "Agent (step 15)".

## Goal

Let the model decide what to search, how often and when to answer, and measure whether that answers better than `ask()`, which searches once. Example: "Er glassskade dekket både i ansvar og kasko?" needs passages from two policies. `ask()` gets one top 5 for the whole question. The agent can search each policy on its own.

## Non-goals

- An agent framework (LangGraph and the like). The loop is a short Python function, like the rest of the repository.
- Other providers. The agent uses OpenAI function calling only; `ask()` keeps every provider.
- Memory across questions, or a chat history.
- Changing `ask()`, search or the questions.

## Design

`src/generation/agent.py`, with `ask_agent(question)`. It returns the same `AskResult` as `ask_detailed()`, plus the list of tool calls.

The loop:

1. The input guardrails run first, as in `ask()`. A blocked question gets no model call.
1. `gpt-5-mini` at `LLM_EFFORT=low`, the `ask()` generator, gets the question, the rules of the `ask()` prompt (answer only from the excerpts, refuse otherwise, answer in the question's language), the 5 policy file names and three tools:
   - `search(query, policy=None)`: `hybrid_bm25`, top 5 chunks, each with its `[Dokument: ..., side: ...]` header. With `policy`, the top 5 of that policy among the top 30.
   - `read_page(doc_name, page_number)`: every chunk on that page.
   - `answer(is_covered_in_context, answer, citations)`: the `RagAnswer` fields. It ends the loop.
1. Our code runs each tool call and sends back the result, until the model calls `answer`. At most 6 rounds; in the last one the model must call `answer`.
1. The output guardrails check the answer against every chunk the agent saw.

A search with the question's own words uses its saved embedding. A new query is embedded with Gemini, on the free tier.

## Evaluation

`python -m src.evals.generation_eval run --pipeline agent` answers the 20 questions of the answer evaluation and logs the run like every other generation run, with the tool calls per answer. The code checks, the judge and the report work on it unchanged.

Compared with the step 11 `ask()` run (`20261130T091945686897Z-generation`):

- Human grades. You grade the answers that differ from step 11. I show each one in the chat (question, answer sentence, agent answer) and you reply `c`, `p` or `w`. An unchanged answer keeps its grade.
- The code checks: `refusal`, `right_policy`, `quote_real`, `page_real`, `cites_answer`, `context_recall`, `language`.
- Tool calls per question, tokens, cost and latency.

## Known flaws

- 20 questions, of which 17 were already correct with `ask()`. Only 3 answers can get better; a difference of one or two answers is noise.
- The agent sees more chunks than `ask()`, so `context_recall` and `quote_real` are easier for it to pass. The report gives the number of chunks seen.
- One run. `gpt-5-mini` doesn't give the same tool calls twice.
- No question in the set was written to need two searches. A gain, if any, shows on questions that weren't designed for it. Questions that need two policies are a later step (plan: "Two-policy questions").

## Cost

`ask()` costs $0.031 for the 20 questions: 41,177 tokens in, 10,562 out. The agent resends the chunks it has seen in each round, so about 3 times the input and twice the output: about $0.10. The run stops if it passes $0.30. Gemini embeddings for new queries: free tier, about 60 calls.

## Acceptance criteria

1. Unit tests with a fake model: a tool call runs the tool and the result goes back; `answer` ends the loop; the round limit forces an answer; a blocked question makes no call; the output checks see every chunk the agent saw. No API call.
1. One logged agent run, graded by you where the answers differ.
1. A README section: grades and checks against `ask()`, tool calls per question, cost and latency, and a verdict.
