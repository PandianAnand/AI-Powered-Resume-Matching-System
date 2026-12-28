import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator
from production.data import generate
from production.retrieval import DenseIndex, Engine, Reranker
from production.metrics import Metrics
from production.limits import TokenBucket

log = logging.getLogger(__name__)
class SearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000)
    method: Literal["keyword", "semantic", "hybrid", "reranked"] = "hybrid"
    top_k: int = Field(default=10, ge=1, le=50)
    @field_validator("query")
    @classmethod
    def clean(cls, v):
        v = v.strip()
        if len(v) < 3:
            raise ValueError("Query must have at least 3 non-whitespace characters")
        return v

def default_engine():
    records = generate()
    backend = os.getenv("INFERENCE_BACKEND", "pytorch")
    if backend not in ("pytorch", "onnx_fp32", "onnx_int8"):
        raise ValueError("Invalid INFERENCE_BACKEND")
    model_dir = os.getenv("ONNX_MODEL_DIR", "runtime/onnx")
    reranker = Reranker(backend, model_dir)
    engine = Engine(records, DenseIndex(records, os.getenv("DEMO_DB", "runtime/demo.db"), backend, model_dir), reranker)
    engine.backend = backend
    return engine

def create_app(factory=default_engine):
    @asynccontextmanager
    async def lifespan(app):
        app.state.metrics = Metrics()
        app.state.limiter = TokenBucket(int(os.getenv('SEARCHES_PER_MINUTE','0')), burst=8)
        app.state.engine = factory()
        try:
            yield
        finally:
            app.state.engine.close()

    app = FastAPI(title="TalentSearch synthetic retrieval demo", version="0.2.0", lifespan=lifespan)
    slots = threading.BoundedSemaphore(8)
    @app.get("/dashboard", include_in_schema=False)
    def dashboard():
        return FileResponse(Path(__file__).with_name("dashboard.html"))
    @app.get("/metrics")
    def metrics():
        return {**app.state.metrics.snapshot(), "cache": app.state.engine.cache_stats(), "inference_backend": getattr(app.state.engine, "backend", "custom")}
    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(Path(__file__).with_name("index.html"))
    @app.get("/health")
    def health():
        return {"status":"ok", "records":len(app.state.engine.records), "synthetic":True}
    @app.post("/v1/search")
    def search(body: SearchRequest):
        if not app.state.limiter.allow():
            raise HTTPException(429, 'Public demo rate limit reached; retry shortly', headers={'Retry-After':'5'})
        if not slots.acquire(blocking=False):
            app.state.metrics.finish(body.method, "overload", 0, admitted=False)
            raise HTTPException(503, "Search capacity reached; retry later", headers={"Retry-After":"1"})
        app.state.metrics.start()
        start = time.perf_counter()
        outcome = "error"
        try:
            results = app.state.engine.search(body.query, body.method, body.top_k)
            elapsed = (time.perf_counter()-start)*1000
            log.info("search method=%s count=%d latency_ms=%.2f",body.method,len(results),elapsed)
            outcome = "ok"
            return {"method":body.method,"synthetic":True,"latency_ms":round(elapsed,2),"results":results}
        except Exception:
            log.error("Search failed for method=%s",body.method)
            raise HTTPException(503,"Search temporarily unavailable") from None
        finally:
            app.state.metrics.finish(body.method, outcome, (time.perf_counter()-start)*1000)
            slots.release()
    return app

app = create_app()
