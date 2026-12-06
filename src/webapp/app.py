"""FastAPI app forwarding to an independent model worker, without ML imports."""

import asyncio
from contextlib import asynccontextmanager

from aiohttp import ClientError, ClientSession, ClientTimeout
from fastapi.responses import JSONResponse, RedirectResponse, Response

from .contracts import (ErrorResponse, HealthResponse, ModelResponse, TranslationRequest,
                        TranslationResponse, make_app)


def create_app(model_url="http://127.0.0.1:8766"):
    @asynccontextmanager
    async def lifespan(app):
        async with ClientSession(timeout=ClientTimeout(total=120)) as session:
            app.state.model_session = session
            yield

    app = make_app("SIYAQ Translation API", lifespan)
    failures = {503: {"model": ErrorResponse}, 504: {"model": ErrorResponse}}

    async def proxy(path, payload=None):
        try:
            async with app.state.model_session.request(
                "POST" if payload is not None else "GET", model_url.rstrip("/") + path,
                json=payload, timeout=ClientTimeout(total=3 if path == "/health" else 120),
                allow_redirects=False,
            ) as response:
                body = await response.read()
                headers = {key: response.headers[key] for key in ("Retry-After", "Allow")
                           if key in response.headers}
                return Response(content=body, status_code=response.status,
                                media_type="application/json", headers=headers)
        except asyncio.TimeoutError:
            return JSONResponse({"error": "Model worker timed out"}, status_code=504)
        except ClientError:
            return JSONResponse({"error": "Model worker is unavailable; start scripts/serve_model.py"},
                                status_code=503)

    @app.get("/", include_in_schema=False)
    async def root():
        return RedirectResponse("/docs", status_code=302)

    @app.get("/health", response_model=HealthResponse, responses=failures, tags=["Status"])
    async def health():
        """Check whether the separate model worker is ready and busy."""
        return await proxy("/health")

    @app.get("/model", response_model=ModelResponse, responses=failures, tags=["Status"])
    async def model_info():
        """Inspect the checkpoint, device, language direction and token limits."""
        return await proxy("/model")

    @app.post("/translate", response_model=TranslationResponse, tags=["Translation"],
              responses={**failures, 400: {"model": ErrorResponse}, 413: {"model": ErrorResponse},
                         415: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
    async def translate(payload: TranslationRequest):
        """Translate English to Arabic with bounded greedy decoding."""
        return await proxy("/translate", payload.model_dump())

    return app
