import httpx
import pytest
import respx

from llm_gateway.providers import OpenAICompatProvider, ProviderError
from llm_gateway.schemas import ChatRequest

BASE = "https://upstream.test/v1"
REQ = ChatRequest.model_validate(
    {"model": "chat", "messages": [{"role": "user", "content": "hi"}], "temperature": 0}
)
OK_BODY = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "gpt-4o-mini-2024-07-18",
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
}


def provider() -> OpenAICompatProvider:
    return OpenAICompatProvider("up", BASE, "sk-test", 5, upstream_model="gpt-4o-mini")


@respx.mock
async def test_sends_auth_and_upstream_model_and_returns_client_model() -> None:
    route = respx.post(f"{BASE}/chat/completions").respond(200, json=OK_BODY)
    resp = await provider().complete(REQ)
    sent = route.calls.last.request
    assert sent.headers["authorization"] == "Bearer sk-test"
    assert b'"model":"gpt-4o-mini"' in sent.content
    assert b"stream" not in sent.content
    assert resp.model == "chat"
    assert resp.usage.total_tokens == 4


@pytest.mark.parametrize(
    ("status", "retryable"), [(429, True), (503, True), (400, False), (401, False)]
)
@respx.mock
async def test_status_codes_map_to_retryability(status: int, retryable: bool) -> None:
    respx.post(f"{BASE}/chat/completions").respond(status, json={"error": {}})
    with pytest.raises(ProviderError) as info:
        await provider().complete(REQ)
    assert info.value.retryable is retryable
    assert info.value.status_code == status


@respx.mock
async def test_timeout_and_connection_errors_are_retryable() -> None:
    respx.post(f"{BASE}/chat/completions").mock(side_effect=httpx.ReadTimeout("slow"))
    with pytest.raises(ProviderError, match="timeout") as info:
        await provider().complete(REQ)
    assert info.value.retryable

    respx.post(f"{BASE}/chat/completions").mock(side_effect=httpx.ConnectError("refused"))
    with pytest.raises(ProviderError, match="ConnectError"):
        await provider().complete(REQ)


@respx.mock
async def test_garbage_body_is_a_retryable_error() -> None:
    respx.post(f"{BASE}/chat/completions").respond(200, text="<html>proxy error</html>")
    with pytest.raises(ProviderError, match="invalid response") as info:
        await provider().complete(REQ)
    assert info.value.retryable
