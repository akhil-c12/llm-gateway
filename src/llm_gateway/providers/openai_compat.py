"""Client for any OpenAI-compatible ``POST /v1/chat/completions`` endpoint."""

from __future__ import annotations

import httpx

from llm_gateway.providers.base import ProviderError
from llm_gateway.schemas import ChatRequest, ChatResponse

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


class OpenAICompatProvider:
    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str | None,
        timeout_s: float,
        upstream_model: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.name = name
        self._upstream_model = upstream_model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers=headers,
            timeout=httpx.Timeout(timeout_s),
            transport=transport,
        )

    async def complete(self, req: ChatRequest) -> ChatResponse:
        body = req.model_dump(exclude_none=True, exclude={"stream"})
        if self._upstream_model:
            body["model"] = self._upstream_model
        try:
            resp = await self._client.post("/chat/completions", json=body)
        except httpx.TimeoutException as exc:
            raise ProviderError(f"{self.name}: timeout", retryable=True) from exc
        except httpx.TransportError as exc:
            raise ProviderError(f"{self.name}: {type(exc).__name__}", retryable=True) from exc

        if resp.status_code >= 400:
            raise ProviderError(
                f"{self.name}: upstream returned {resp.status_code}",
                retryable=resp.status_code in RETRYABLE_STATUS,
                status_code=resp.status_code,
            )
        try:
            parsed = ChatResponse.model_validate(resp.json())
        except ValueError as exc:
            raise ProviderError(f"{self.name}: invalid response body", retryable=True) from exc
        # Report the model the client asked for, not the upstream alias.
        return parsed.model_copy(update={"model": req.model})

    async def aclose(self) -> None:
        await self._client.aclose()
