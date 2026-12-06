"""Browser-facing documentation and bounded HTTP forwarding, without ML imports."""

import asyncio
from pathlib import Path

from aiohttp import ClientError, ClientSession, ClientTimeout, web

ASSETS = Path(__file__).with_name("static")
SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; "
                               "connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'",
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-store",
}


def create_app(model_url="http://127.0.0.1:8766"):
    session_key = web.AppKey("model_session", ClientSession)

    @web.middleware
    async def errors(request, handler):
        try:
            return await handler(request)
        except web.HTTPException as error:
            headers = {"Allow": error.headers["Allow"]} if "Allow" in error.headers else None
            return web.json_response({"error": error.reason}, status=error.status, headers=headers)

    app = web.Application(client_max_size=16 * 1024, middlewares=[errors])

    async def session_context(application):
        async with ClientSession(timeout=ClientTimeout(total=120)) as session:
            application[session_key] = session
            yield

    async def proxy(request):
        body = await request.read() if request.method == "POST" else None
        timeout = ClientTimeout(total=3 if request.path == "/health" else 120)
        try:
            async with app[session_key].request(
                request.method, model_url.rstrip("/") + request.path, data=body,
                headers={"Content-Type": request.headers.get("Content-Type", "application/octet-stream")},
                timeout=timeout, allow_redirects=False,
            ) as response:
                payload = await response.read()
                headers = {key: response.headers[key] for key in ("Retry-After", "Allow")
                           if key in response.headers}
                return web.Response(body=payload, status=response.status, content_type="application/json",
                                    headers=headers)
        except asyncio.TimeoutError:
            return web.json_response({"error": "Model worker timed out"}, status=504)
        except ClientError:
            return web.json_response({"error": "Model worker is unavailable; start scripts/serve_model.py"},
                                     status=503)

    async def root(request):
        return web.Response(status=302, headers={"Location": "/docs"})

    async def docs(request):
        return web.Response(text=(ASSETS / "docs.html").read_text(), content_type="text/html",
                            headers=SECURITY_HEADERS)

    async def asset(request):
        name = request.match_info["name"]
        if name not in ("docs.js", "docs.css"):
            raise web.HTTPNotFound()
        content_type = "text/javascript" if name.endswith(".js") else "text/css"
        return web.Response(text=(ASSETS / name).read_text(), content_type=content_type,
                            headers=SECURITY_HEADERS)

    app.cleanup_ctx.append(session_context)
    app.add_routes([web.get("/", root), web.get("/docs", docs), web.get("/docs/", docs),
                    web.get("/docs/{name}", asset), web.get("/health", proxy),
                    web.get("/model", proxy), web.post("/translate", proxy)])
    return app
