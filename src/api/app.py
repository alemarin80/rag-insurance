"""FastAPI service exposing the insurance RAG pipeline and user feedback logging.

Endpoints:
    GET  /          - Name and the not-affiliated note.
    GET  /health    - Verifies Postgres connectivity.
    POST /ask       - Runs RAG (default hybrid_bm25) and returns grounded answer + citations,
                      with the guardrail record (step 13) as `guard`.
    POST /ask/agent - The step 15 agent: the same response plus its tool calls as `steps`.
    POST /feedback  - Logs thumbs-up/down user feedback to Postgres for eval loops.

Access (step 17): with API_KEYS set (comma-separated), /ask, /ask/agent and /feedback need an
X-API-Key header with one of the keys. /ask and /ask/agent also allow RATE_PER_MINUTE requests
per key (default 10, kept in memory) and DAILY_LIMIT requests per day for all keys together
(default 100, counted in the api_usage table). Without API_KEYS, as on a laptop, no key is needed.

Usage:
    uvicorn src.api.app:app --reload
"""

import hmac
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import Depends, FastAPI, HTTPException, Security
from fastapi.responses import FileResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from src.ingestion.db import get_conn, init_schema
from src.generation.agent import ask_agent
from src.generation.rag import AskResult, ask_detailed, Citation
from src.retrieval.search import RetrievedChunk

NOTE = (
    "Not affiliated with Fremtind. Answers come from Fremtind's public policy terms, "
    "may be wrong, and are not advice."
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Validate hosted configuration and warm the retrieval index."""
    if os.getenv("API_REQUIRE_KEY") == "1" and not api_keys():
        raise RuntimeError("API_KEYS must contain a key when API_REQUIRE_KEY=1.")
    if os.getenv("API_INIT_SCHEMA", "1") != "0":
        init_schema()
    from src.retrieval import bm25

    bm25.get_index()  # build the in-memory BM25 index once, not on the first request
    if not api_keys():
        print("API_KEYS is not set: /ask, /ask/agent and /feedback need no key. Set it before you deploy.")
    yield


app = FastAPI(
    title="Insurance RAG API",
    description=NOTE + " Ask questions about Norwegian insurance terms. Click Authorize and enter your API key.",
    lifespan=lifespan,
)

CHAT_DIR = Path(__file__).with_name("chat")
app.mount("/chat/assets", StaticFiles(directory=CHAT_DIR / "assets"), name="chat-assets")


@app.get("/chat", include_in_schema=False)
def chat():
    return FileResponse(CHAT_DIR / "index.html", media_type="text/html", headers={
        "Cache-Control": "no-store",
        "Content-Security-Policy": (
            "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
            "connect-src 'self'; manifest-src 'self'; frame-ancestors 'none'; "
            "base-uri 'none'; form-action 'none'"
        ),
        "Referrer-Policy": "no-referrer",
        "X-Content-Type-Options": "nosniff",
    })


api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_recent: dict[str, deque] = defaultdict(deque)  # request times per key, for RATE_PER_MINUTE


def api_keys() -> list[str]:
    """The accepted keys from API_KEYS; empty means no key is needed."""
    return [k.strip() for k in os.getenv("API_KEYS", "").split(",") if k.strip()]


def require_key(key: str | None = Security(api_key_header)) -> str:
    """Return the caller's key, or raise 401. Without API_KEYS every caller is "local"."""
    keys = api_keys()
    if not keys:
        if os.getenv("API_REQUIRE_KEY") == "1":
            raise HTTPException(status_code=503, detail="API authentication is not configured.")
        return "local"
    if key and any(hmac.compare_digest(key.encode(), k.encode()) for k in keys):
        return key
    raise HTTPException(status_code=401, detail="Missing or wrong X-API-Key header.")


def check_rate(key: str) -> None:
    """Raise 429 if this key sent RATE_PER_MINUTE requests in the last 60 seconds."""
    limit = int(os.getenv("RATE_PER_MINUTE", "10"))
    now, recent = time.monotonic(), _recent[key]
    while recent and now - recent[0] > 60:
        recent.popleft()
    if len(recent) >= limit:
        raise HTTPException(status_code=429, detail=f"More than {limit} requests a minute. Wait a minute.")
    recent.append(now)


def count_today() -> int:
    """Add this request to today's count in api_usage and return the new count."""
    with get_conn() as conn:
        return conn.execute(
            "INSERT INTO api_usage (day, requests) VALUES (CURRENT_DATE, 1) "
            "ON CONFLICT (day) DO UPDATE SET requests = api_usage.requests + 1 RETURNING requests;"
        ).fetchone()[0]


def paid_request(key: str = Depends(require_key)) -> None:
    """Checks for requests that call the model: the key, the rate per key, then the daily limit."""
    check_rate(key)
    limit = int(os.getenv("DAILY_LIMIT", "100"))
    if count_today() > limit:
        raise HTTPException(status_code=429, detail=f"The daily limit of {limit} questions is reached. Try again tomorrow.")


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


class AgentRequest(BaseModel):
    question: str = Field(..., min_length=3)


class AgentResponse(AskResponse):
    steps: list[dict] = []  # the agent's tool calls: round, tool, arguments, chunk ids


class FeedbackRequest(BaseModel):
    question: str
    answer: str
    rating: int = Field(..., description="1 for thumbs-up, -1 for thumbs-down")
    comment: str | None = None


@app.get("/")
def root():
    """Name, the not-affiliated note and where the docs are."""
    return {"name": "Insurance RAG API", "note": NOTE, "docs": "/docs"}


@app.get("/health")
def health():
    """Verify database connectivity."""
    try:
        with get_conn() as conn:
            conn.execute("SELECT 1;")
        return {"status": "ok"}
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))


def response_fields(r: AskResult) -> dict:
    """The AskResponse fields of an answer, without the question in the guard record."""
    guard = r.guard
    if "input" in guard:  # don't echo the question back; say only what was masked
        guard = {**guard, "input": {k: v for k, v in guard["input"].items() if k != "question"}}
    return dict(
        is_covered_in_context=r.answer.is_covered_in_context,
        answer=r.answer.answer,
        citations=r.answer.citations,
        latency_ms=r.latency_ms,
        chunks=[ChunkOut.from_chunk(c) for c in r.chunks],
        guard=guard,
    )


@app.post("/ask", response_model=AskResponse, dependencies=[Depends(paid_request)])
def ask_endpoint(req: AskRequest):
    """Answer an insurance policy question with grounded citations."""
    return AskResponse(**response_fields(ask_detailed(req.question, mode=req.mode, top_k=req.top_k)))


@app.post("/ask/agent", response_model=AgentResponse, dependencies=[Depends(paid_request)])
def ask_agent_endpoint(req: AgentRequest):
    """Answer with the step 15 agent, which chooses its own searches. OpenAI or Azure OpenAI only."""
    try:
        r = ask_agent(req.question)
    except SystemExit as e:  # the agent needs LLM_PROVIDER=openai or azure
        raise HTTPException(status_code=503, detail=str(e))
    return AgentResponse(**response_fields(r), steps=r.steps)


@app.post("/feedback", dependencies=[Depends(require_key)])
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