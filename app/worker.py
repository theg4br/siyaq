"""Build the worker HTTP boundary around an explicitly supplied model service."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from .contracts import make_app
from .routes.worker import router


def create_app(service):
    @asynccontextmanager
    async def lifespan(app):
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="siyaq-inference")
        app.state.executor = executor
        app.state.service = service
        app.state.inflight = None
        try:
            yield
        finally:
            await asyncio.to_thread(executor.shutdown, wait=True, cancel_futures=True)

    app = make_app("SIYAQ Model Worker", lifespan)
    app.include_router(router)
    return app
