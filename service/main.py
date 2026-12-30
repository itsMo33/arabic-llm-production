"""FastAPI gateway in front of an OpenAI-compatible model server."""

import json
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field, field_validator

from arabic_llm.prompt import build_messages

from .config import Settings

LATENCY_BUCKETS = (0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 7.5, 10, 15, 20, 30, 60)
REQUESTS = Counter("summarizer_requests_total", "HTTP requests", ["path", "status"])
LATENCY = Histogram("summarizer_request_seconds", "End-to-end latency", ["path"], buckets=LATENCY_BUCKETS)
TOKENS = Counter("summarizer_tokens_total", "Tokens processed", ["kind"])
UPSTREAM_ERRORS = Counter("summarizer_upstream_errors_total", "Model server failures", ["reason"])
IN_FLIGHT = Gauge("summarizer_requests_in_flight", "Summaries being processed")
KNOWN_PATHS = {"/summarize", "/health", "/metrics"}
ARABIC = re.compile(r"[\u0621-\u064a]")

log = logging.getLogger("summarizer")


class SummarizeRequest(BaseModel):
    text: str = Field(min_length=50, max_length=100_000, description="Arabic news article")

    @field_validator("text")
    @classmethod
    def mostly_arabic(cls, value: str) -> str:
        letters = sum(c.isalpha() for c in value)
        if letters == 0 or len(ARABIC.findall(value)) / letters < 0.5:
            raise ValueError("text must be mostly Arabic")
        return value.strip()


class SummarizeResponse(BaseModel):
    summary: str
    truncated: bool
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    request_id: str


class Truncator:
    """Cuts articles at the same token limit that training and offline evaluation use."""

    def __init__(self, settings: Settings):
        self.max_tokens = settings.max_article_tokens
        self.max_chars = settings.max_article_chars
        self.tokenizer = None
        if settings.tokenizer_path:
            if not Path(settings.tokenizer_path).is_file():
                raise FileNotFoundError(f"TOKENIZER_PATH does not exist: {settings.tokenizer_path}")
            from tokenizers import Tokenizer

            self.tokenizer = Tokenizer.from_file(settings.tokenizer_path)

    def __call__(self, text: str) -> tuple[str, bool]:
        if self.tokenizer is None:
            return text[: self.max_chars], len(text) > self.max_chars
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if len(ids) <= self.max_tokens:
            return text, False
        return self.tokenizer.decode(ids[: self.max_tokens]).rstrip("\ufffd"), True


def create_app(settings: Settings | None = None, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    settings = settings or Settings()
    truncate = Truncator(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        logging.getLogger("httpx").setLevel(logging.WARNING)
        limits = httpx.Limits(max_connections=200, max_keepalive_connections=50)
        async with httpx.AsyncClient(
            base_url=settings.model_url, timeout=settings.request_timeout_s, transport=transport, limits=limits
        ) as client:
            app.state.client = client
            yield

    app = FastAPI(title="Arabic News Summarizer", version="1.0.0", lifespan=lifespan)

    @app.middleware("http")
    async def observe(request: Request, call_next):
        request.state.request_id = uuid.uuid4().hex[:12]
        path = request.url.path if request.url.path in KNOWN_PATHS else "other"
        start = time.perf_counter()
        status = 500
        in_flight = IN_FLIGHT if path == "/summarize" else None
        if in_flight:
            in_flight.inc()
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request.state.request_id
            return response
        finally:
            seconds = time.perf_counter() - start
            if in_flight:
                in_flight.dec()
            REQUESTS.labels(path, str(status)).inc()
            LATENCY.labels(path).observe(seconds)
            if path in ("/summarize", "other"):
                # Article text is never logged.
                entry = {
                    "request_id": request.state.request_id,
                    "method": request.method,
                    "path": path,
                    "status": status,
                    "latency_ms": round(seconds * 1000, 1),
                    **getattr(request.state, "log_fields", {}),
                }
                log.info(json.dumps(entry))

    @app.post("/summarize", response_model=SummarizeResponse)
    async def summarize(body: SummarizeRequest, request: Request) -> SummarizeResponse:
        start = time.perf_counter()
        article, truncated = truncate(body.text)
        payload = {
            "model": settings.model_name,
            "messages": build_messages(article),
            "max_tokens": settings.max_new_tokens,
            "temperature": 0,
            "repetition_penalty": 1.0,
        }
        try:
            reply = await request.app.state.client.post("/v1/chat/completions", json=payload)
            reply.raise_for_status()
            data = reply.json()
            summary = data["choices"][0]["message"]["content"].strip()
            usage = data["usage"]
        except httpx.TimeoutException as e:
            UPSTREAM_ERRORS.labels("timeout").inc()
            raise HTTPException(504, "model server timed out") from e
        except httpx.HTTPStatusError as e:
            UPSTREAM_ERRORS.labels("bad_status").inc()
            raise HTTPException(502, "model server returned an error") from e
        except httpx.HTTPError as e:
            UPSTREAM_ERRORS.labels("unreachable").inc()
            raise HTTPException(503, "model server is unreachable") from e
        except (KeyError, IndexError, AttributeError, ValueError) as e:
            UPSTREAM_ERRORS.labels("bad_reply").inc()
            raise HTTPException(502, "model server sent an unexpected reply") from e
        TOKENS.labels("prompt").inc(usage["prompt_tokens"])
        TOKENS.labels("completion").inc(usage["completion_tokens"])
        request.state.log_fields = {
            "chars": len(body.text),
            "truncated": truncated,
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"],
        }
        return SummarizeResponse(
            summary=summary,
            truncated=truncated,
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
            request_id=request.state.request_id,
        )

    @app.get("/health")
    async def health(request: Request, response: Response) -> dict:
        try:
            ready = (await request.app.state.client.get("/health", timeout=3)).status_code == 200
        except httpx.HTTPError:
            ready = False
        response.status_code = 200 if ready else 503
        return {"status": "ok" if ready else "model_unavailable", "model": settings.model_name}

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
