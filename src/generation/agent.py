"""Tool-calling agent over the policies (step 15).

ask() searches once and answers from the top 5 chunks. ask_agent() lets the model decide: it can
search several times (in all policies or in one), read a whole page, and then answer. The loop is
plain Python over OpenAI function calling (Responses API):

    1. send the question, the instructions and the tools to the model
    2. if it calls search or read_page, run it here and send the result back
    3. repeat until it calls answer, at most MAX_ROUNDS times; in the last round it must answer

The guardrails run as in ask(): the input checks before the first call, the output checks on the
answer against every chunk the agent saw.
"""

import json
import time

from openai.lib._pydantic import to_strict_json_schema
from pydantic import ValidationError

from src import guardrails
from src.generation.rag import HEADER, AskResult, RagAnswer, build_answer_model
from src.ingestion.db import get_conn
from src.llm import _client, resolve, resolve_effort
from src.retrieval.search import RetrievedChunk, search

MODE = "hybrid_bm25"
TOP_K = 5
POLICY_POOL = 30  # search(policy=...) keeps that policy's best 5 among the top 30
MAX_ROUNDS = 6

INSTRUCTIONS = """You are an insurance policy assistant for these policy documents:
{policies}

Use the tools to find the policy text, then call answer:
- search(query, policy): the 5 best passages, from all documents or from one document. Search again,
  with other words or per document, when the passages don't answer the question.
- read_page(doc_name, page_number): every passage on one page, for example when a passage is cut off.

Answer ONLY using the passages the tools returned. If they do not contain enough
information to answer reliably, set excerpts_answer_question=false and state that it is not found in the policy excerpts.
If the excerpts say that something is not covered or is excluded, that is an answer: set excerpts_answer_question=true
and cite the exclusion.
Write the answer in the same language as the question.
Cite each passage you use with its doc_name, page_number and a short exact quote.
Quote word for word. Where you leave out words inside a quote, write ... in their place."""


def policy_names() -> list[str]:
    """The document names in the chunks table."""
    with get_conn() as conn:
        return [r[0] for r in conn.execute("SELECT DISTINCT doc_name FROM chunks ORDER BY doc_name;").fetchall()]


def page_chunks(doc_name: str, page_number: int) -> list[RetrievedChunk]:
    """Every chunk that starts on the page, including identical chunks stored under another page."""
    source = json.dumps([{"doc_name": doc_name, "page_number": page_number}])
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, doc_name, page_number, content, sources FROM chunks "
            "WHERE (doc_name = %s AND page_number = %s) OR sources @> %s::jsonb ORDER BY id;",
            (doc_name, page_number, source),
        ).fetchall()
    return [RetrievedChunk(id=r[0], doc_name=r[1], page_number=r[2], content=r[3], score=0.0, sources=r[4]) for r in rows]


def tools(policies: list[str]) -> list[dict]:
    """The three function tools, with strict schemas so the arguments always parse."""
    names = {"type": "string", "enum": policies}
    return [
        {
            "type": "function", "name": "search", "strict": True,
            "description": "Search the policy text. Returns the 5 best passages, each with its document and page.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search words, in Norwegian"},
                    "policy": {"anyOf": [names, {"type": "null"}], "description": "One document to search in, or null for all"},
                },
                "required": ["query", "policy"], "additionalProperties": False,
            },
        },
        {
            "type": "function", "name": "read_page", "strict": True,
            "description": "Return every passage on one page of one document.",
            "parameters": {
                "type": "object",
                "properties": {"doc_name": names, "page_number": {"type": "integer"}},
                "required": ["doc_name", "page_number"], "additionalProperties": False,
            },
        },
        {
            "type": "function", "name": "answer", "strict": True,
            "description": "Give the final answer with its citations. Ends the conversation.",
            "parameters": to_strict_json_schema(build_answer_model(policies)),
        },
    ]


def show(chunks: list[RetrievedChunk]) -> str:
    """Tool output: the chunks with the same header the generator prompt of ask() uses."""
    if not chunks:
        return "No passages found."
    return "\n\n".join(HEADER.format(doc_name=c.doc_name, page_number=c.page_number) + f"\n{c.content}" for c in chunks)


def run_tool(name: str, args: dict, question: str, query_vector: list[float] | None) -> list[RetrievedChunk]:
    """Run search or read_page. A search with the question's own words reuses its saved embedding."""
    if name == "read_page":
        return page_chunks(args["doc_name"], args["page_number"])
    vector = query_vector if args["query"].strip() == question.strip() else None
    if args.get("policy"):
        pool = search(args["query"], mode=MODE, top_k=POLICY_POOL, query_vector=vector)
        return [c for c in pool if c.doc_name == args["policy"]][:TOP_K]
    return search(args["query"], mode=MODE, top_k=TOP_K, query_vector=vector)


def ask_agent(question: str, query_vector: list[float] | None = None) -> AskResult:
    """Answer with the tool loop. Returns the AskResult of ask_detailed(), with the tool calls in .steps."""
    t0 = time.perf_counter()
    guard: dict = {}
    if guardrails.enabled():
        guard = {"input": guardrails.check_input(question)}
        if guard["input"]["blocked"]:
            refusal = RagAnswer(
                is_covered_in_context=False, answer=guardrails.MESSAGES[guard["input"]["blocked"]], citations=[]
            )
            return AskResult(refusal, [], int((time.perf_counter() - t0) * 1000), None, None, guard)
        if guard["input"]["masked"]:
            question, query_vector = guard["input"]["question"], None  # the saved vector is of the unmasked text

    provider, model = resolve("llm")
    if provider not in ("openai", "azure"):
        raise SystemExit(f"The agent uses OpenAI function calling (openai or azure); LLM_PROVIDER is {provider}.")
    effort = resolve_effort("llm")
    policies = policy_names()
    answer_model = build_answer_model(policies)
    instructions = INSTRUCTIONS.format(policies="\n".join(f"- {p}" for p in policies))
    client = _client(provider)

    items: list = [{"role": "user", "content": question}]
    seen: dict[int, RetrievedChunk] = {}
    steps: list[dict] = []
    tokens_in = tokens_out = 0
    answer = None
    for rnd in range(1, MAX_ROUNDS + 1):
        last = rnd == MAX_ROUNDS
        res = client.responses.create(
            model=model, instructions=instructions, input=items, tools=tools(policies),
            tool_choice={"type": "function", "name": "answer"} if last else "required",
            **({"reasoning": {"effort": effort}} if effort else {}),
        )
        tokens_in += res.usage.input_tokens
        tokens_out += res.usage.output_tokens
        items += res.output
        calls = [o for o in res.output if o.type == "function_call"]
        final = next((c for c in calls if c.name == "answer"), None)
        if final:
            try:
                answer = answer_model.model_validate_json(final.arguments)
                steps.append({"round": rnd, "tool": "answer"})
                break
            except ValidationError as e:
                if last:
                    raise RuntimeError(f"The agent's answer doesn't match the schema: {e}") from e
                items.append({"type": "function_call_output", "call_id": final.call_id, "output": f"Invalid answer: {e}"})
                continue
        for call in calls:
            args = json.loads(call.arguments)
            found = run_tool(call.name, args, question, query_vector)
            for c in found:
                seen.setdefault(c.id, c)
            steps.append({"round": rnd, "tool": call.name, "args": args, "chunk_ids": [c.id for c in found]})
            items.append({"type": "function_call_output", "call_id": call.call_id, "output": show(found)})
    if answer is None:
        raise RuntimeError(f"The agent gave no answer in {MAX_ROUNDS} rounds.")

    chunks = list(seen.values())
    if guard:
        guard["output"] = guardrails.check_output(
            question, answer.is_covered_in_context, answer.answer,
            [c.model_dump() for c in answer.citations],
            [{"doc_name": c.doc_name, "page_number": c.page_number, "content": c.content, "sources": c.sources} for c in chunks],
            INSTRUCTIONS,
        )
        if guard["output"]["prompt_leak"]:
            answer = RagAnswer(is_covered_in_context=False, answer=guardrails.MESSAGES["prompt_leak"], citations=[])
    latency_ms = int((time.perf_counter() - t0) * 1000)
    return AskResult(answer, chunks, latency_ms, tokens_in, tokens_out, guard, steps)
