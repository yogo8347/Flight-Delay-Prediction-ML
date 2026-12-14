"""HTTP service:  uvicorn flight_delay.api:app --port 8000   (model directory from $FLIGHT_MODEL_DIR, default ./model)"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from . import __version__
from .model import Scorer, UnknownCode
from .schema import BatchRequest, BatchResponse, MonthQuery, Result

log = logging.getLogger("flight_delay")


def create_app(model_dir: str | None = None) -> FastAPI:
    model_dir = model_dir or os.environ.get("FLIGHT_MODEL_DIR", "model")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            app.state.scorer = Scorer(model_dir)
        except Exception as exc:
            app.state.scorer, app.state.load_error = None, repr(exc)
            log.error("model failed to load from %s: %s", model_dir, exc)
        yield

    app = FastAPI(title="Flight delay risk", version=__version__, lifespan=lifespan)

    def scorer() -> Scorer:
        if app.state.scorer is None:
            raise HTTPException(503, f"model not loaded: {app.state.load_error}")
        return app.state.scorer

    def run(queries):
        try:
            return scorer().score([q.model_dump() for q in queries])
        except UnknownCode as exc:
            raise HTTPException(422, str(exc))

    @app.get("/health")
    def health():
        ok = app.state.scorer is not None
        body = {"status": "ok" if ok else "degraded", "service_version": __version__}
        body.update({"model_version": app.state.scorer.version} if ok else {"error": app.state.load_error})
        return body

    @app.get("/model")
    def model_info():
        return scorer().metadata

    @app.get("/options")
    def options():
        s = scorer()
        return {"carriers": s.carriers, "airports": s.airports}

    @app.post("/predict", response_model=Result)
    def predict(q: MonthQuery):
        return run([q])[0]

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(req: BatchRequest):
        return {"results": run(req.queries)}

    return app


app = create_app()
