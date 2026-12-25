from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from llm_gateway.schemas import ChatRequest, ChatResponse


class ProviderError(Exception):
    """An upstream failure.

    ``retryable`` is True when another provider may succeed (timeouts,
    connection errors, 429/5xx). It's False for errors that would fail the same
    way anywhere, like a 400 for a malformed request.
    """

    def __init__(self, message: str, *, retryable: bool, status_code: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class ProviderResult:
    response: ChatResponse
    provider: str
    tier: str = "direct"
    reason: str = "static"
    complexity_score: float | None = None
    fallbacks: int = 0


class Provider(Protocol):
    name: str

    async def complete(self, req: ChatRequest) -> ChatResponse: ...

    async def aclose(self) -> None: ...
