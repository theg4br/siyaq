"""Public local API routes; inference is delegated to the separate worker."""

from fastapi import APIRouter, Request
from fastapi.responses import RedirectResponse

from ..contracts import (ErrorResponse, HealthResponse, ModelResponse, TranslationRequest,
                         TranslationResponse)
from ..proxy import proxy

router = APIRouter()
failures = {503: {"model": ErrorResponse}, 504: {"model": ErrorResponse}}


@router.get("/", include_in_schema=False)
async def root():
    return RedirectResponse("/docs", status_code=302)


@router.get("/health", response_model=HealthResponse, responses=failures, tags=["Status"])
async def health(request: Request):
    """Check whether the separate model worker is ready and busy."""
    return await proxy(request, "/health")


@router.get("/model", response_model=ModelResponse, responses=failures, tags=["Status"])
async def model_info(request: Request):
    """Inspect the checkpoint, device, language direction and token limits."""
    return await proxy(request, "/model")


@router.post("/translate", response_model=TranslationResponse, tags=["Translation"],
             responses={**failures, 400: {"model": ErrorResponse}, 413: {"model": ErrorResponse},
                        415: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
async def translate(payload: TranslationRequest, request: Request):
    """Translate English to Arabic with bounded greedy decoding."""
    return await proxy(request, "/translate", payload.model_dump())
