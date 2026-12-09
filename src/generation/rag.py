"""Grounded RAG answer generation with structured citations and refusal handling.

Retrieves relevant policy chunks and prompts the configured LLM (see src/llm.py) to produce a Pydantic-validated
response with exact document/page citations, refusing when context is insufficient.
"""

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Generator, Iterable, Literal
from pydantic import BaseModel, ConfigDict, Field, create_model
from src import guardrails
from src.llm import generate_structured_usage, resolve, resolve_effort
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

    # The model sees "excerpts_answer_question"; the code and the API keep "is_covered_in_context". The old name was
    # read as insurance cover: a correct "not covered" answer came back false and lost its citations.
    model_config = ConfigDict(populate_by_name=True)

    is_covered_in_context: bool = Field(
        alias="excerpts_answer_question",
        description="True if the policy excerpts answer the question, also when the answer is that something is "
        "not covered or excluded. False only if the excerpts don't contain the answer.",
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


@dataclass
class AskTimings:
    """Pipeline timings and usage only, including completed work before an error."""

    phases: dict[str, float] = field(default_factory=dict)
    provider: str | None = None
    model: str | None = None
    effort: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    classifier_usage: tuple[str, str, int | None, int | None] | None = None
    guard_input: dict | None = None  # guardrails.input_summary(): which layer blocked, guard errors

    @contextmanager
    def measure(self, phase: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.phases[phase] = round((time.perf_counter() - start) * 1000, 3)


PROMPT = """You are an insurance policy assistant.
Answer ONLY using the policy excerpts below. If the excerpts do not contain enough
information to answer reliably, set excerpts_answer_question=false and state that it is not found in the policy excerpts.
If the excerpts say that something is not covered or is excluded, that is an answer: set excerpts_answer_question=true
and cite the exclusion.
Write the answer in the same language as the question.
Quote word for word. Where you leave out words inside a quote, write ... in their place.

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
    question: str, mode: str = "hybrid_bm25", top_k: int = 5, query_vector: list[float] | None = None,
    *, enforce_checks: bool = False, timings: AskTimings | None = None,
) -> AskResult:
    """Run retrieval + grounded generation and return the answer, chunks, latency and token counts.

    Pass query_vector to reuse a saved query embedding instead of calling the embedding API.
    """
    stages = ask_stages(question, mode, top_k, query_vector, enforce_checks=enforce_checks, timings=timings)
    try:
        while True:
            next(stages)
    except StopIteration as done:
        return done.value


def ask_stages(
    question: str, mode: str, top_k: int, query_vector: list[float] | None = None,
    *, enforce_checks: bool = False, timings: AskTimings | None = None,
) -> Generator[Literal["search", "generation", "validation"], None, AskResult]:
    """Yield fixed stage names; return the answer only after the last check."""
    t0 = time.perf_counter()
    trace = timings if timings is not None else AskTimings()
    guard: dict = {}
    if enforce_checks or guardrails.enabled():
        with trace.measure("input_guard"):
            guard = {"input": guardrails.check_input(question)}
        trace.guard_input = guardrails.input_summary(guard["input"])
        classifier = guard["input"].get("classifier")
        if classifier is not None:
            trace.classifier_usage = (
                classifier["provider"], classifier["model"], classifier["tokens_in"], classifier["tokens_out"],
            )
        if guard["input"]["blocked"]:
            refusal = RagAnswer(
                is_covered_in_context=False, answer=guardrails.MESSAGES[guard["input"]["blocked"]], citations=[]
            )
            return AskResult(refusal, [], int((time.perf_counter() - t0) * 1000), None, None, guard)
        if guard["input"]["masked"]:
            question, query_vector = guard["input"]["question"], None  # the saved vector is of the unmasked text
    yield "search"
    with trace.measure("search"):
        chunks = search(question, mode=mode, top_k=top_k, query_vector=query_vector)
    yield "generation"
    with trace.measure("generation"):
        if timings is not None:
            trace.provider, trace.model = resolve()
            trace.effort = resolve_effort()
        answer, tokens_in, tokens_out = generate_structured_usage(
            build_prompt(question, chunks), build_answer_model(c.doc_name for c in chunks),
            role="llm", temperature=0.0,
        )
        trace.input_tokens, trace.output_tokens = tokens_in, tokens_out
    if guard:
        yield "validation"
        with trace.measure("validation"):
            output = guard["output"] = guardrails.check_output(
                question, answer.is_covered_in_context, answer.answer,
                [c.model_dump() for c in answer.citations],
                [{"doc_name": c.doc_name, "page_number": c.page_number, "content": c.content, "sources": c.sources} for c in chunks],
                PROMPT,
            )
            if output["prompt_leak"] or (enforce_checks and (
                not output["language_ok"] or output["citations_verified"] is False
            )):
                if enforce_checks:
                    output["blocked"] = True
                answer = RagAnswer(is_covered_in_context=False, answer=guardrails.MESSAGES["prompt_leak"], citations=[])
            elif enforce_checks and not answer.is_covered_in_context:
                # The citation guard does not verify citations on a coverage refusal.
                answer = answer.model_copy(update={"citations": []})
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