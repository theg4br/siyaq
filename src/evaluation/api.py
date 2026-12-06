"""Independent FastAPI worker with serialized, cancellation-safe model calls."""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi.responses import JSONResponse

from webapp.contracts import (ErrorResponse, HealthResponse, ModelResponse, TranslationRequest,
                              TranslationResponse, make_app)


def create_app(service):
    inflight = None

    @asynccontextmanager
    async def lifespan(app):
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="siyaq-inference")
        app.state.executor = executor
        try:
            yield
        finally:
            await asyncio.to_thread(executor.shutdown, wait=True, cancel_futures=True)

    app = make_app("SIYAQ Model Worker", lifespan)

    @app.get("/health", response_model=HealthResponse, tags=["Status"])
    async def health():
        return {"status": "ok", "model_loaded": True,
                "busy": inflight is not None and not inflight.done()}

    @app.get("/model", response_model=ModelResponse, tags=["Status"])
    async def model_info():
        return service.info

    @app.post("/translate", response_model=TranslationResponse, tags=["Translation"],
              responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse},
                         500: {"model": ErrorResponse}})
    async def translate(payload: TranslationRequest):
        nonlocal inflight
        if payload.max_new_tokens >= service.max_length:
            return JSONResponse({"error": "Generation exceeds model positional capacity"}, status_code=400)
        if inflight is not None and not inflight.done():
            return JSONResponse({"error": "Model is busy; retry shortly"}, status_code=503,
                                headers={"Retry-After": "1"})
        # The concurrent Future survives HTTP cancellation and prevents overlap.
        inflight = app.state.executor.submit(service.translate, payload.text, payload.max_new_tokens)
        try:
            return await asyncio.shield(asyncio.wrap_future(inflight))
        except ValueError as error:
            return JSONResponse({"error": str(error)}, status_code=400)
        except Exception:
            logging.exception("Inference request failed")
            return JSONResponse({"error": "Internal inference error; inspect server logs"}, status_code=500)

    return app
