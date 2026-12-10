"""FastAPI service exposing the insurance RAG pipeline and user feedback logging.

Endpoints:
    GET  /          - Name and the not-affiliated note.
    GET  /health    - Verifies Postgres connectivity.
    POST /ask       - Runs RAG (default hybrid_bm25) and returns grounded answer + citations,
                      with the guardrail record (step 13) as `guard`.
    POST /ask/stream - Runs the same RAG pipeline, with progress and a checked final answer over SSE.
    POST /ask/agent - The step 15 agent: the same response plus its tool calls as `steps`.
    POST /feedback  - Logs thumbs-up/down user feedback to Postgres for eval loops.

Access (step 17): with API_KEYS set (comma-separated), all POST routes need an X-API-Key header
with one of the keys. The ask routes also allow RATE_PER_MINUTE requests
per key (default 10, kept in memory) and DAILY_LIMIT requests per day for all keys together
(default 100, counted in the api_usage table). Without API_KEYS, as on a laptop, no key is needed.
CI_API_KEYS (comma-separated) are keys for the post-deploy check: accepted like API_KEYS, not counted
toward DAILY_LIMIT, and tagged source "ci" in the request metrics so the alerts can leave them out.

Usage:
    uvicorn src.api.app:app --reload
"""

import hmac
import json
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from src.api.metrics import ASK_PATHS, AskMetricsMiddleware, RequestMetrics
from src.ingestion.db import get_conn, init_schema
from src.generation.agent import ask_agent
from src.generation.rag import AskResult, ask_detailed, ask_stages, Citation
from src.retrieval.search import RetrievedChunk

NOTE = (
    "Not affiliated with Fremtind. Answers come from Fremtind's public policy terms, "
    "may be wrong, and are not advice."
)
ASK_ERROR = "Unable to answer the question."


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
        print("API_KEYS is not set: POST routes need no key. Set it before you deploy.")
    yield


app = FastAPI(
    title="Insurance RAG API",
    description=NOTE + " Ask questions about Norwegian insurance terms. Click Authorize and enter your API key.",
    lifespan=lifespan,
)
app.add_middleware(AskMetricsMiddleware)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    if request.method == "POST" and request.url.path in ASK_PATHS:
        # FastAPI's default 422 payload can include the supplied value.
        return JSONResponse({"detail": "Invalid question, retrieval mode, or top_k."}, status_code=422)
    return await request_validation_exception_handler(request, exc)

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
_rate_lock = Lock()


def api_keys() -> list[str]:
    """The accepted keys from API_KEYS; empty means no key is needed."""
    return [k.strip() for k in os.getenv("API_KEYS", "").split(",") if k.strip()]


def ci_keys() -> list[str]:
    """Keys for the post-deploy check (CI_API_KEYS)."""
    return [k.strip() for k in os.getenv("CI_API_KEYS", "").split(",") if k.strip()]


def is_ci_key(key: str) -> bool:
    return any(hmac.compare_digest(key.encode(), k.encode()) for k in ci_keys())


def require_key(key: str | None = Security(api_key_header)) -> str:
    """Return the caller's key, or raise 401. Without API_KEYS every caller is "local"."""
    keys = api_keys() + ci_keys() if api_keys() else []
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
    with _rate_lock:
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


def paid_request(request: Request, key: str = Depends(require_key)) -> None:
    """Checks for requests that call the model: the key, the rate per key, then the daily limit."""
    if is_ci_key(key):
        metrics = getattr(request.state, "ask_metrics", None)
        if metrics is not None:
            metrics.source = "ci"
        check_rate(key)
        return
    try:
        check_rate(key)
        limit = int(os.getenv("DAILY_LIMIT", "100"))
        count = count_today()
    except HTTPException:
        raise
    except (Exception, SystemExit):
        raise HTTPException(status_code=503, detail=ASK_ERROR) from None
    if count > limit:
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
    """Return answer fields without question text or classifier free text in guard metadata."""
    guard = r.guard
    if "input" in guard:  # don't echo the question back; say only what was masked
        input_guard = {k: v for k, v in guard["input"].items() if k != "question"}
        if input_guard.get("classifier"):
            input_guard["classifier"] = {k: v for k, v in input_guard["classifier"].items() if k != "reason"}
        guard = {**guard, "input": input_guard}
    return dict(
        is_covered_in_context=r.answer.is_covered_in_context,
        answer=r.answer.answer,
        citations=r.answer.citations,
        latency_ms=r.latency_ms,
        chunks=[ChunkOut.from_chunk(c) for c in r.chunks],
        guard=guard,
    )


def checked_response(result: AskResult, metrics: RequestMetrics) -> AskResponse:
    response = AskResponse(**response_fields(result))
    if response.guard.get("input", {}).get("blocked"):
        metrics.outcome = "input_blocked"
    elif response.guard.get("output", {}).get("blocked"):
        metrics.outcome = "output_blocked"
    else:
        metrics.outcome = "answered" if response.is_covered_in_context else "refused"
    return response


@app.post("/ask", response_model=AskResponse, dependencies=[Depends(paid_request)])
def ask_endpoint(req: AskRequest, request: Request):
    """Answer an insurance policy question with grounded citations."""
    metrics: RequestMetrics = request.state.ask_metrics
    metrics.mode = req.mode
    try:
        result = ask_detailed(req.question, mode=req.mode, top_k=req.top_k,
                              enforce_checks=True, timings=metrics.timings)
        return checked_response(result, metrics)
    except (Exception, SystemExit) as e:
        metrics.outcome, metrics.error_type = "error", type(e).__name__
        raise HTTPException(status_code=503, detail=ASK_ERROR) from None


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def stream_answer(req: AskRequest, metrics: RequestMetrics):
    yield sse("progress", {"stage": "accepted"})
    try:
        stages = ask_stages(req.question, req.mode, req.top_k, enforce_checks=True, timings=metrics.timings)
        try:
            while True:
                yield sse("progress", {"stage": next(stages)})
        except StopIteration as done:
            response = checked_response(done.value, metrics)
        yield sse("done", response.model_dump(mode="json"))
    except (Exception, SystemExit) as e:
        metrics.outcome, metrics.error_type = "error", type(e).__name__
        yield sse("error", {"message": ASK_ERROR})


@app.post("/ask/stream", response_class=StreamingResponse, dependencies=[Depends(paid_request)],
          responses={200: {"content": {"text/event-stream": {}}}})
def ask_stream_endpoint(req: AskRequest, request: Request):
    """Send fixed progress events followed by one checked result or a sanitized error."""
    metrics: RequestMetrics = request.state.ask_metrics
    metrics.mode = req.mode
    return StreamingResponse(stream_answer(req, metrics), media_type="text/event-stream", headers={
        "Cache-Control": "no-store", "X-Accel-Buffering": "no",
    })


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