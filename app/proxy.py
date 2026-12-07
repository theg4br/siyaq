"""HTTP forwarding only: never import or construct a translation model here."""

import asyncio

from aiohttp import ClientError, ClientTimeout
from fastapi.responses import JSONResponse, Response


async def proxy(request, path, payload=None):
    state = request.app.state
    try:
        async with state.model_session.request(
            "POST" if payload is not None else "GET", state.model_url + path,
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
