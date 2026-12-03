"""Grounded RAG answer generation with structured citations and refusal handling.

Retrieves relevant policy chunks and prompts the configured LLM (see src/llm.py) to produce a Pydantic-validated
response with exact document/page citations, refusing when context is insufficient.
"""

import time
from dataclasses import dataclass, field
from typing import Iterable, Literal
from pydantic import BaseModel, Field, create_model
from src import guardrails
from src.llm import generate_structured_usage
from src.retrieval.search import search, RetrievedChunk


# Step 8: the old header "[file.pdf | side 2]" was once copied whole into doc_name (q031).
HEADER = "[Dokument: {doc_name}, side: {page_number}]"
DOC_NAME_DESCRIPTION = "Filnavnet til dokumentet, for eksempel fremtind_bil_ansvar.pdf, uten sidetall."


class Citation(BaseModel):
    """Source reference pointing to a specific policy document and page."""

    doc_name: str = Field(description=DOC_NAME_DESCRIPTION)
    page_number: int
    quote: str = Field(description="Short exact phrase from the chunk supporting the answer")


class RagAnswer(BaseModel):
    """Structured RAG output enforcing grounding and explicit refusal."""

    is_covered_in_context: bool = Field(
        description="False if the policy context does not answer the question"
    )
    answer: str = Field(
        description="Concise answer in the same language as the question, or explicit refusal"
    )
    citations: list[Citation]


def build_answer_model(doc_names: Iterable[str]) -> type[RagAnswer]:
    """Return a RagAnswer subclass whose citations may name only the given files.

    Structured output then can't return a doc_name outside the retrieved chunks.
    With no names, returns RagAnswer itself.
    """
    names = tuple(sorted(set(doc_names)))
    if not names:
        return RagAnswer
    cite = create_model(
        "Citation", __base__=Citation,
        doc_name=(Literal[names], Field(description=DOC_NAME_DESCRIPTION)),
    )
    return create_model("RagAnswer", __base__=RagAnswer, citations=(list[cite], ...))


@dataclass
class AskResult:
    """One answered question with everything needed to log and debug it."""

    answer: RagAnswer
    chunks: list[RetrievedChunk]
    latency_ms: int
    input_tokens: int | None
    output_tokens: int | None  # includes reasoning tokens
    guard: dict = field(default_factory=dict)  # step 13: what each guardrail found and did; empty when off
    steps: list[dict] = field(default_factory=list)  # step 15: the agent's tool calls; empty for ask()


PROMPT = """You are an insurance policy assistant.
Answer ONLY using the policy excerpts below. If the excerpts do not contain enough
information to answer reliably, set is_covered_in_context=false and state that it is not found in the policy excerpts.
Write the answer in the same language as the question.

Policy excerpts:
{context}

Question: {question}"""


def build_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    """Return the generator prompt for a question and its retrieved chunks."""
    context = "\n\n".join(
        HEADER.format(doc_name=c.doc_name, page_number=c.page_number) + f"\n{c.content}" for c in chunks
    )
    return PROMPT.format(context=context, question=question)


def ask_detailed(
    question: str, mode: str = "hybrid_bm25", top_k: int = 5, query_vector: list[float] | None = None
) -> AskResult:
    """Run retrieval + grounded generation and return the answer, chunks, latency and token counts.

    Pass query_vector to reuse a saved query embedding instead of calling the embedding API.
    """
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
    chunks = search(question, mode=mode, top_k=top_k, query_vector=query_vector)
    prompt = build_prompt(question, chunks)

    answer, tokens_in, tokens_out = generate_structured_usage(
        prompt, build_answer_model(c.doc_name for c in chunks), role="llm", temperature=0.0
    )
    if guard:
        guard["output"] = guardrails.check_output(
            question, answer.is_covered_in_context, answer.answer,
            [c.model_dump() for c in answer.citations],
            [{"doc_name": c.doc_name, "page_number": c.page_number, "content": c.content, "sources": c.sources} for c in chunks],
            PROMPT,
        )
        if guard["output"]["prompt_leak"]:
            answer = RagAnswer(is_covered_in_context=False, answer=guardrails.MESSAGES["prompt_leak"], citations=[])
    latency_ms = int((time.perf_counter() - t0) * 1000)
    return AskResult(answer, chunks, latency_ms, tokens_in, tokens_out, guard)


def ask(
    question: str, mode: str = "hybrid_bm25", top_k: int = 5
) -> tuple[RagAnswer, list[RetrievedChunk], int]:
    """Run retrieval + grounded generation, returning (answer, chunks, latency_ms)."""
    r = ask_detailed(question, mode=mode, top_k=top_k)
    return r.answer, r.chunks, r.latency_ms


if __name__ == "__main__":
    ans, _, ms = ask("Hvem gjelder bilforsikringen for?")
    print(f"[{ms}ms] Covered={ans.is_covered_in_context}\n{ans.answer}\nCitations: {ans.citations}")