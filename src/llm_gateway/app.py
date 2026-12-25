"""FastAPI application factory and lifespan (startup / graceful shutdown)."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request, Response

from llm_gateway import __version__
from llm_gateway.api.errors import GatewayError, gateway_error_handler
from llm_gateway.api.routes import router
from llm_gateway.config import Settings, get_settings
from llm_gateway.log import configure_logging, get_logger
from llm_gateway.services import Services

log = get_logger(__name__)


def create_app(settings: Settings | None = None, services: Services | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        svc = services or Services.create(settings)
        app.state.services = svc
        log.info("startup", version=__version__, env=settings.env, models=svc.router.models())
        try:
            yield
        finally:
            # Uvicorn stops accepting connections and drains in-flight requests
            # before this runs; then we close pools so nothing is cut mid-write.
            await svc.close()
            log.info("shutdown_complete")

    app = FastAPI(title="llm-gateway", version=__version__, lifespan=lifespan)
    app.add_exception_handler(GatewayError, gateway_error_handler)
    app.include_router(router)

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id, path=request.url.path)
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        if request.url.path not in {"/healthz", "/readyz", "/metrics"}:
            log.info("request", method=request.method, status=response.status_code)
        return response

    return app
