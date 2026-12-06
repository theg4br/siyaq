"""Typed HTTP contracts and bounded request handling shared by both services."""

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator


class TranslationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    text: str = Field(min_length=1, max_length=4000,
                      examples=["The committee approved the resolution."])
    max_new_tokens: int = Field(default=64, ge=1, le=128)

    @field_validator("text")
    @classmethod
    def nonblank_text(cls, value):
        if not value.strip():
            raise ValueError("text must not be blank")
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as error:
            raise ValueError("text must contain valid Unicode") from error
        return value


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    busy: bool


class ModelResponse(BaseModel):
    project: str
    checkpoint: str
    checkpoint_sha256: str
    completed_steps: int
    device: str
    source_language: str
    target_language: str
    max_input_tokens: int
    max_new_tokens: int
    decoding: str
    warning: str


class TranslationResponse(BaseModel):
    translation: str
    source_language: str
    target_language: str
    input_tokens: int
    generated_tokens: int
    limit_reached: bool
    checkpoint_steps: int
    warning: str


class ErrorResponse(BaseModel):
    error: str


class RequestBounds:
    """Bound streamed bodies before FastAPI JSON parsing, including chunked input."""

    def __init__(self, app, limit=16 * 1024):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        if headers.get(b"content-type", b"").split(b";", 1)[0].strip().lower() != b"application/json":
            return await JSONResponse({"error": "Content-Type must be application/json"}, 415)(scope, receive, send)
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body.extend(message.get("body", b""))
            if len(body) > self.limit:
                return await JSONResponse({"error": "Request body exceeds 16 KiB"}, 413)(scope, receive, send)
            if not message.get("more_body", False):
                break
        delivered = False

        async def bounded_receive():
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, bounded_receive, send)


def make_app(title, lifespan):
    app = FastAPI(title=title, version="0.1.0", lifespan=lifespan,
                  description="Local English-to-Arabic inference. Experimental checkpoint; "
                              "translation quality is not established.",
                  swagger_ui_parameters={"defaultModelsExpandDepth": -1, "persistAuthorization": False})
    app.add_middleware(RequestBounds)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, error):
        # Do not echo request text or invalid Unicode into validation responses.
        details = [{key: item[key] for key in ("loc", "msg", "type")} for item in error.errors()]
        return JSONResponse({"detail": details}, status_code=422)

    return app
