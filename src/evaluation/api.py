"""Local development HTTP interface for a fixed English-to-Arabic checkpoint."""

import asyncio
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import sentencepiece as spm
import torch
from aiohttp import web

from data.cleaning import normalize_text
from data.common import sha256_file
from training.checkpoints import load_model_checkpoint
from .decoding import greedy_decode

WARNING = "Experimental checkpoint; translation quality is not established."


def json_response(body, *, status=200, headers=None):
    return web.json_response(body, status=status, headers=headers,
                             dumps=lambda value: json.dumps(value, ensure_ascii=False))


def validate_request(body, capacity):
    if not isinstance(body, dict) or set(body) - {"text", "max_new_tokens"}:
        raise ValueError("Expected a JSON object with text and optional max_new_tokens only")
    text = body.get("text")
    if not isinstance(text, str) or not text.strip() or len(text) > 4000:
        raise ValueError("text must be a non-empty string of at most 4000 characters")
    maximum = min(128, capacity - 1)
    tokens = body.get("max_new_tokens", min(64, maximum))
    if isinstance(tokens, bool) or not isinstance(tokens, int) or not 1 <= tokens <= maximum:
        raise ValueError(f"max_new_tokens must be an integer between 1 and {maximum}")
    return text, tokens


class TranslationService:
    def __init__(self, checkpoint, data_dir, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        data_dir = Path(data_dir)
        release_path = data_dir / "release_manifest.json"
        tokenizer_path = data_dir / "tokenizer/shared_bpe.model"
        release = json.loads(release_path.read_text())
        self.model, metadata = load_model_checkpoint(checkpoint, self.device)
        if (release["status"] != "ready"
                or metadata.get("tokenizer_sha256") != sha256_file(tokenizer_path)
                or metadata.get("release_manifest_sha256") != sha256_file(release_path)):
            raise ValueError("Checkpoint, tokenizer and validated data release must match")
        self.model.eval()
        self.processor = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
        self.max_length = self.model.max_length
        self.info = {"project": "SIYAQ", "checkpoint": Path(checkpoint).name,
                     "checkpoint_sha256": sha256_file(Path(checkpoint)),
                     "completed_steps": metadata.get("completed_steps"),
                     "device": str(self.device), "source_language": "en", "target_language": "ar",
                     "max_input_tokens": self.max_length, "max_new_tokens": min(128, self.max_length - 1),
                     "decoding": "greedy", "warning": WARNING}

    def translate(self, text, max_new_tokens):
        text = normalize_text(text)
        if not text:
            raise ValueError("Input must not be empty after normalization")
        ids = self.processor.encode(text, add_bos=True, add_eos=True)
        if len(ids) > self.max_length:
            raise ValueError(f"Input exceeds {self.max_length} tokens including BOS/EOS; not truncated")
        generated = greedy_decode(self.model, torch.tensor([ids], device=self.device),
                                  max_new_tokens=max_new_tokens)[0].tolist()
        tokens = [token for token in generated if token not in (0, 2, 3)]
        return {"translation": self.processor.decode(tokens), "source_language": "en",
                "target_language": "ar", "input_tokens": len(ids),
                "generated_tokens": len(generated) - 1, "limit_reached": 3 not in generated,
                "checkpoint_steps": self.info["completed_steps"], "warning": WARNING}


@web.middleware
async def json_errors(request, handler):
    try:
        return await handler(request)
    except web.HTTPException as error:
        headers = {"Allow": error.headers["Allow"]} if "Allow" in error.headers else None
        return json_response({"error": error.reason}, status=error.status, headers=headers)
    except Exception:
        logging.exception("Inference request failed")
        return json_response({"error": "Internal inference error; inspect server logs"}, status=500)


def create_app(service):
    """Keep model calls serialized even when a client disconnects mid-request."""
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="siyaq-inference")
    inflight = None
    app = web.Application(client_max_size=16 * 1024, middlewares=[json_errors])

    async def health(request):
        return json_response({"status": "ok", "model_loaded": True,
                              "busy": inflight is not None and not inflight.done()})

    async def model_info(request):
        return json_response(service.info)

    async def translate(request):
        nonlocal inflight
        if request.content_type != "application/json":
            return json_response({"error": "Content-Type must be application/json"}, status=415)
        try:
            body = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            return json_response({"error": "Invalid JSON body"}, status=400)
        try:
            text, tokens = validate_request(body, service.max_length)
        except ValueError as error:
            return json_response({"error": str(error)}, status=400)
        if inflight is not None and not inflight.done():
            return json_response({"error": "Model is busy; retry shortly"}, status=503,
                                 headers={"Retry-After": "1"})
        # No await between the busy check and submission. The concurrent Future
        # outlives HTTP cancellation, so disconnects cannot unlock a running model.
        inflight = executor.submit(service.translate, text, tokens)
        try:
            result = await asyncio.shield(asyncio.wrap_future(inflight))
        except ValueError as error:
            return json_response({"error": str(error)}, status=400)
        return json_response(result)

    async def cleanup(application):
        await asyncio.to_thread(executor.shutdown, wait=True, cancel_futures=True)

    app.add_routes([web.get("/health", health), web.get("/model", model_info),
                    web.post("/translate", translate)])
    app.on_cleanup.append(cleanup)
    return app
