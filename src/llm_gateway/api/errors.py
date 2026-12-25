"""OpenAI-style error bodies: ``{"error": {"message", "type", "code"}}``."""

from __future__ import annotations

from fastapi import Request
from fastapi.responses import JSONResponse

from llm_gateway.schemas import ErrorBody, ErrorResponse


class GatewayError(Exception):
    def __init__(
        self,
        status_code: int,
        message: str,
        type_: str,
        code: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = ErrorResponse(error=ErrorBody(message=message, type=type_, code=code))
        self.headers = headers or {}


async def gateway_error_handler(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, GatewayError)
    return JSONResponse(exc.body.model_dump(), status_code=exc.status_code, headers=exc.headers)
