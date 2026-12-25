from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest
from asgi_lifespan import LifespanManager

from llm_gateway.app import create_app
from llm_gateway.config import Settings
from llm_gateway.db import Database
from llm_gateway.services import Services
from tests.integration.conftest import REDIS_URL

UPSTREAM = "https://upstream.test/v1"
CHAT = {
    "model": "fake-model",
    "messages": [{"role": "user", "content": "hello there"}],
    "temperature": 0,
}


def settings(db_url: str, **overrides: object) -> Settings:
    base: dict[str, object] = {
        "_env_file": None,
        "env": "test",
        "log_json": False,
        "database_url": db_url,
        "redis_url": REDIS_URL,
        "providers": [
            {"name": "flaky", "kind": "openai", "base_url": UPSTREAM, "timeout_s": 2},
            {"name": "fake", "kind": "fake"},
        ],
        "routes": {
            "fake-model": ["fake"],
            "with-fallback": ["flaky", "fake"],
            "only-flaky": ["flaky"],
        },
        "default_rate_limit_rpm": 600,
        "default_burst": 50,
        "breaker_failure_threshold": 2,
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


class UpstreamStub:
    """Stands in for an OpenAI-compatible upstream; counts calls."""

    def __init__(self) -> None:
        self.status = 503
        self.calls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        return httpx.Response(self.status, json={"error": {"message": "stub"}})


@pytest.fixture
def upstream() -> UpstreamStub:
    return UpstreamStub()


@pytest.fixture
async def gateway(
    clean_db: str, redis: object, upstream: UpstreamStub
) -> AsyncIterator[tuple[httpx.AsyncClient, str]]:
    db = Database(clean_db)
    _, api_key = await db.create_key("test-key")
    await db.close()
    cfg = settings(clean_db)
    services = Services.create(cfg, transport=httpx.MockTransport(upstream))
    app = create_app(cfg, services=services)
    async with LifespanManager(app) as mgr:
        transport = httpx.ASGITransport(app=mgr.app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://gw",
            headers={"Authorization": f"Bearer {api_key}"},
        ) as client:
            yield client, api_key


async def test_health_and_readiness(gateway: tuple[httpx.AsyncClient, str]) -> None:
    client, _ = gateway
    assert (await client.get("/healthz")).json() == {"status": "ok"}
    ready = await client.get("/readyz")
    assert ready.status_code == 200
    assert ready.json() == {"ready": True, "checks": {"redis": "ok", "postgres": "ok"}}


async def test_rejects_missing_and_invalid_keys(gateway: tuple[httpx.AsyncClient, str]) -> None:
    client, _ = gateway
    r = await client.post("/v1/chat/completions", json=CHAT, headers={"Authorization": ""})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "missing_api_key"
    r = await client.post(
        "/v1/chat/completions", json=CHAT, headers={"Authorization": "Bearer gw-wrong"}
    )
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "invalid_api_key"


async def test_chat_then_cache_hit_and_usage(gateway: tuple[httpx.AsyncClient, str]) -> None:
    client, _ = gateway
    first = await client.post("/v1/chat/completions", json=CHAT)
    assert first.status_code == 200, first.text
    assert first.headers["x-cache"] == "MISS"
    assert first.headers["x-provider"] == "fake"
    assert first.json()["choices"][0]["message"]["content"] == "echo: hello there"
    assert first.headers["x-request-id"]

    second = await client.post("/v1/chat/completions", json=CHAT)
    assert second.headers["x-cache"] == "HIT"
    assert second.json() == first.json()

    sampled = await client.post("/v1/chat/completions", json={**CHAT, "temperature": 0.8})
    assert "x-cache" not in sampled.headers  # sampling requests bypass the cache

    usage = (await client.get("/v1/usage")).json()
    assert usage == {
        "key_name": "test-key",
        "requests": 3,
        "cached_requests": 1,
        "prompt_tokens": 4,  # cached responses aren't billed twice
        "completion_tokens": 6,
        "total_tokens": 10,
    }


async def test_falls_back_when_primary_is_down(
    gateway: tuple[httpx.AsyncClient, str], upstream: UpstreamStub
) -> None:
    client, _ = gateway
    body = {**CHAT, "model": "with-fallback", "temperature": 0.5}

    for _ in range(3):
        r = await client.post("/v1/chat/completions", json=body)
        assert r.status_code == 200
        assert r.headers["x-provider"] == "fake"
    assert upstream.calls == 2  # breaker opened after 2 failures; 3rd skipped flaky

    metrics = (await client.get("/metrics")).text
    assert 'llmgw_circuit_state{provider="flaky"} 1.0' in metrics
    assert 'llmgw_provider_calls_total{provider="flaky",result="skipped_open"} 1.0' in metrics


async def test_502_when_every_provider_fails(
    gateway: tuple[httpx.AsyncClient, str], upstream: UpstreamStub
) -> None:
    client, _ = gateway
    upstream.status = 500
    r = await client.post("/v1/chat/completions", json={**CHAT, "model": "only-flaky"})
    assert r.status_code == 502
    assert r.json()["error"]["code"] == "all_providers_failed"


async def test_unknown_model_and_streaming(gateway: tuple[httpx.AsyncClient, str]) -> None:
    client, _ = gateway
    r = await client.post("/v1/chat/completions", json={**CHAT, "model": "gpt-9"})
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "model_not_found"
    r = await client.post("/v1/chat/completions", json={**CHAT, "stream": True})
    assert r.status_code == 400
    models = (await client.get("/v1/models")).json()
    assert [m["id"] for m in models["data"]] == ["fake-model", "only-flaky", "with-fallback"]


async def test_per_key_rate_limit(clean_db: str, redis: object) -> None:
    db = Database(clean_db)
    _, api_key = await db.create_key("tight", rate_limit_rpm=1, burst=2)
    await db.close()
    app = create_app(settings(clean_db))
    async with (
        LifespanManager(app) as mgr,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mgr.app),
            base_url="http://gw",
            headers={"Authorization": f"Bearer {api_key}"},
        ) as client,
    ):
        codes = [
            (await client.post("/v1/chat/completions", json=CHAT)).status_code for _ in range(3)
        ]
        assert codes == [200, 200, 429]
        limited = await client.post("/v1/chat/completions", json=CHAT)
        assert limited.headers["retry-after"] == "60"
        assert limited.headers["x-ratelimit-remaining"] == "0"
        assert limited.json()["error"]["type"] == "rate_limit_error"


async def test_readiness_fails_when_redis_is_unreachable(clean_db: str) -> None:
    cfg = settings(clean_db, redis_url="redis://localhost:1/0", redis_pool_timeout_s=0.5)
    app = create_app(cfg)
    async with (
        LifespanManager(app) as mgr,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mgr.app), base_url="http://gw"
        ) as client,
    ):
        assert (await client.get("/healthz")).status_code == 200  # liveness stays up
        ready = await client.get("/readyz")
        assert ready.status_code == 503
        body = ready.json()
        assert body["ready"] is False
        assert body["checks"]["postgres"] == "ok"
        assert body["checks"]["redis"].startswith("error")
