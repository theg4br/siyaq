"""Worker endpoints with serialized, cancellation-safe model execution."""

import asyncio
import logging

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from ..contracts import (ErrorResponse, HealthResponse, ModelResponse, TranslationRequest,
                         TranslationResponse)

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Status"])
async def health(request: Request):
    inflight = request.app.state.inflight
    return {"status": "ok", "model_loaded": True,
            "busy": inflight is not None and not inflight.done()}


@router.get("/model", response_model=ModelResponse, tags=["Status"])
async def model_info(request: Request):
    return request.app.state.service.info


@router.post("/translate", response_model=TranslationResponse, tags=["Translation"],
             responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse},
                        500: {"model": ErrorResponse}})
async def translate(payload: TranslationRequest, request: Request):
    state = request.app.state
    if payload.max_new_tokens >= state.service.max_length:
        return JSONResponse({"error": "Generation exceeds model positional capacity"}, status_code=400)
    if state.inflight is not None and not state.inflight.done():
        return JSONResponse({"error": "Model is busy; retry shortly"}, status_code=503,
                            headers={"Retry-After": "1"})
    # No await between checking and reserving the slot. The concurrent Future
    # survives HTTP cancellation and keeps subsequent requests from overlapping.
    state.inflight = state.executor.submit(state.service.translate, payload.text, payload.max_new_tokens)
    try:
        return await asyncio.shield(asyncio.wrap_future(state.inflight))
    except ValueError as error:
        return JSONResponse({"error": str(error)}, status_code=400)
    except Exception:
        logging.exception("Inference request failed")
        return JSONResponse({"error": "Internal inference error; inspect server logs"}, status_code=500)
