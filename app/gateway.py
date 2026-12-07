"""Build the model-free, browser-facing FastAPI gateway."""

from contextlib import asynccontextmanager

from aiohttp import ClientSession, ClientTimeout

from .contracts import make_app
from .routes.gateway import router


def create_app(model_url="http://127.0.0.1:8766"):
    @asynccontextmanager
    async def lifespan(app):
        async with ClientSession(timeout=ClientTimeout(total=120)) as session:
            app.state.model_session = session
            app.state.model_url = model_url.rstrip("/")
            yield

    app = make_app("SIYAQ Translation API", lifespan)
    app.include_router(router)
    return app
