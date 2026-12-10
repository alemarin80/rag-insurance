"""Emit content-free metrics for the two RAG answer routes."""
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from src.generation.rag import AskTimings
from src.pricing import cost_usd

ASK_PATHS = {"/ask", "/ask/stream"}
GUARD_FIELDS = ("blocked", "blocked_by", "content_safety_ms", "content_safety_error", "classifier_error")
# Uvicorn's existing error-console handler also emits INFO records from this child.
logger = logging.getLogger("uvicorn.error.insurance.ask_metrics")


@dataclass
class RequestMetrics:
    started: float = field(default_factory=time.perf_counter)
    timings: AskTimings = field(default_factory=AskTimings)
    mode: str | None = None
    source: str = "user"  # "ci" for the post-deploy check's key
    outcome: str | None = None
    error_type: str | None = None  # exception class name when outcome is "error"; never the message
    http_status: int | None = None
    first_progress_ms: float | None = None
    first_visible_answer_ms: float | None = None
    complete: bool = False

    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self.started) * 1000, 3)

    def emit(self, endpoint: str) -> None:
        trace = self.timings
        classifier = None
        if trace.classifier_usage is not None:
            provider, model, tokens_in, tokens_out = trace.classifier_usage
            classifier = dict(provider=provider, model=model, input_tokens=tokens_in,
                              output_tokens=tokens_out,
                              estimated_cost_usd=cost_usd(provider, model, tokens_in, tokens_out))
        outcome = self.outcome
        if not self.complete:
            outcome = "incomplete"
        elif outcome is None:
            outcome = {401: "unauthorized", 422: "invalid_request", 429: "limited"}.get(
                self.http_status or 0, "error",
            )
        record = dict(
            event="ask_request", timestamp=datetime.now(timezone.utc).isoformat(),
            endpoint=endpoint, source=self.source, http_status=self.http_status, outcome=outcome, error_type=self.error_type, mode=self.mode,
            input_guard_ms=trace.phases.get("input_guard"), search_ms=trace.phases.get("search"),
            generation_ms=trace.phases.get("generation"), validation_ms=trace.phases.get("validation"),
            total_ms=self.elapsed_ms(), first_progress_ms=self.first_progress_ms,
            first_visible_answer_ms=self.first_visible_answer_ms,
            provider=trace.provider, model=trace.model, effort=trace.effort,
            input_tokens=trace.input_tokens, output_tokens=trace.output_tokens,
            estimated_generation_cost_usd=(
                cost_usd(trace.provider, trace.model, trace.input_tokens, trace.output_tokens)
                if trace.provider is not None and trace.model is not None else None
            ),
            classifier=classifier,
            **{k: (trace.guard_input or {}).get(k) for k in GUARD_FIELDS},
        )
        logger.info(json.dumps(record, separators=(",", ":")))


class AskMetricsMiddleware:
    """Time response sends without logging request or response bodies."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        endpoint = scope.get("path")
        if scope["type"] != "http" or scope["method"] != "POST" or endpoint not in ASK_PATHS:
            await self.app(scope, receive, send)
            return

        metrics = scope.setdefault("state", {})["ask_metrics"] = RequestMetrics()

        async def observed_send(message):
            await send(message)
            if message["type"] == "http.response.start":
                metrics.http_status = message["status"]
            elif message["type"] == "http.response.body":
                body = message.get("body", b"")
                if endpoint == "/ask/stream":
                    if metrics.first_progress_ms is None and body.startswith(b"event: progress\n"):
                        metrics.first_progress_ms = metrics.elapsed_ms()
                    if body.startswith(b"event: done\n"):
                        metrics.first_visible_answer_ms = metrics.elapsed_ms()
                elif metrics.http_status == 200 and body and metrics.first_visible_answer_ms is None:
                    metrics.first_visible_answer_ms = metrics.elapsed_ms()
                if not message.get("more_body", False):
                    metrics.complete = True

        try:
            await self.app(scope, receive, observed_send)
        finally:
            metrics.emit(endpoint)
