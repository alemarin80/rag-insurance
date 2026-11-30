"""FastAPI service exposing the insurance RAG pipeline and user feedback logging.

Endpoints:
    GET  /health   - Verifies Postgres connectivity.
    POST /ask      - Runs RAG (default hybrid_bm25) and returns grounded answer + citations,
                     with the guardrail record (step 13) as `guard`.
    POST /feedback - Logs thumbs-up/down user feedback to Postgres for eval loops.

Usage:
    uvicorn src.api.app:app --reload
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.ingestion.db import get_conn, init_schema
from src.generation.rag import ask_detailed, Citation
from src.retrieval.search import RetrievedChunk


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Ensure the DB schema, including the feedback table, exists on startup."""
    init_schema()
    from src.retrieval import bm25

    bm25.get_index()  # build the in-memory BM25 index once, not on the first request
    yield


app = FastAPI(title="Insurance RAG API", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3)
    mode: str = Field(default="hybrid_bm25", pattern="^(vector|hybrid|bm25|hybrid_bm25)$")  # hybrid_bm25: best without a reranker (steps 4-5)
    top_k: int = Field(default=5, ge=1, le=20)


class Source(BaseModel):
    doc_name: str
    page_number: int


class ChunkOut(BaseModel):
    """A retrieved chunk. `sources` lists every page that has its text."""

    doc_name: str
    page_number: int
    sources: list[Source]

    @classmethod
    def from_chunk(cls, c: RetrievedChunk) -> "ChunkOut":
        return cls(doc_name=c.doc_name, page_number=c.page_number, sources=c.sources)


class AskResponse(BaseModel):
    is_covered_in_context: bool
    answer: str
    citations: list[Citation]
    latency_ms: int
    chunks: list[ChunkOut] = []
    guard: dict = {}  # input and output guardrail results; empty with GUARDRAILS=0


class FeedbackRequest(BaseModel):
    question: str
    answer: str
    rating: int = Field(..., description="1 for thumbs-up, -1 for thumbs-down")
    comment: str | None = None


@app.get("/health")
def health():
    """Verify database connectivity."""
    try:
        with get_conn() as conn:
            conn.execute("SELECT 1;")
        return {"status": "ok"}
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(req: AskRequest):
    """Answer an insurance policy question with grounded citations."""
    r = ask_detailed(req.question, mode=req.mode, top_k=req.top_k)
    guard = r.guard
    if "input" in guard:  # don't echo the question back; say only what was masked
        guard = {**guard, "input": {k: v for k, v in guard["input"].items() if k != "question"}}
    return AskResponse(
        is_covered_in_context=r.answer.is_covered_in_context,
        answer=r.answer.answer,
        citations=r.answer.citations,
        latency_ms=r.latency_ms,
        chunks=[ChunkOut.from_chunk(c) for c in r.chunks],
        guard=guard,
    )


@app.post("/feedback")
def feedback_endpoint(req: FeedbackRequest):
    """Store user feedback in Postgres for offline error analysis."""
    if req.rating not in (-1, 1):
        raise HTTPException(status_code=422, detail="rating must be 1 or -1")
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO user_feedback (question, answer, rating, comment, source) VALUES (%s, %s, %s, %s, 'real');",
            (req.question, req.answer, req.rating, req.comment),
        )
    return {"status": "saved"}