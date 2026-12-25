from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import httpx
import pytest
from asgi_lifespan import LifespanManager

from llm_gateway.app import create_app
from llm_gateway.config import Settings
from llm_gateway.db import Database
from llm_gateway.services import Services
from tests.integration.conftest import REDIS_URL


class ScriptedUpstream:
    """Mock HTTP transport simulating timeout/503/200 per upstream model."""

    def __init__(self) -> None:
        self.cheap_mode: str = "ok"  # "ok" | "timeout" | "503"
        self.strong_mode: str = "ok"
        self.cheap_calls = 0
        self.strong_calls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = request.content.decode()
        if '"cheap-model"' in body:
            self.cheap_calls += 1
            if self.cheap_mode == "timeout":
                raise httpx.ReadTimeout("cheap upstream timed out", request=request)
            if self.cheap_mode == "503":
                return httpx.Response(503, json={"error": {"message": "cheap down"}})
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-cheap",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "cheap-model",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "cheap answer"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
            )

        self.strong_calls += 1
        if self.strong_mode == "503":
            return httpx.Response(503, json={"error": {"message": "strong down"}})
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-strong",
                "object": "chat.completion",
                "created": 1,
                "model": "strong-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "strong answer"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            },
        )


@pytest.fixture
async def smart_gw(
    clean_db: str, redis: object
) -> AsyncIterator[tuple[httpx.AsyncClient, ScriptedUpstream]]:
    db = Database(clean_db)
    _, api_key = await db.create_key("smart-user", rate_limit_rpm=600, burst=50)
    await db.close()

    upstream = ScriptedUpstream()
    cfg = Settings(
        _env_file=None,
        env="test",
        log_json=False,
        database_url=clean_db,
        redis_url=REDIS_URL,
        providers=[
            {
                "name": "cheap-up",
                "kind": "openai",
                "base_url": "https://cheap.test/v1",
                "upstream_model": "cheap-model",
                "timeout_s": 1.0,
                "input_cost_per_1k_usd": 0.001,
                "output_cost_per_1k_usd": 0.002,
            },
            {
                "name": "strong-up",
                "kind": "openai",
                "base_url": "https://strong.test/v1",
                "upstream_model": "strong-model",
                "timeout_s": 1.0,
                "input_cost_per_1k_usd": 0.010,
                "output_cost_per_1k_usd": 0.030,
            },
        ],
        routes={},
        smart_routes={
            "smart-chat": {
                "cheap": ["cheap-up"],
                "strong": ["strong-up"],
                "complexity_threshold": 0.5,
                "fallback_across_tiers": True,
            }
        },
        breaker_failure_threshold=2,
        cache_enabled=False,
    )
    services = Services.create(cfg, transport=httpx.MockTransport(upstream))
    app = create_app(cfg, services=services)
    async with (
        LifespanManager(app) as mgr,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mgr.app),
            base_url="http://gw",
            headers={"Authorization": f"Bearer {api_key}"},
        ) as client,
    ):
        yield client, upstream


async def test_smart_routing_cheap_vs_strong_and_cost_metrics(
    smart_gw: tuple[httpx.AsyncClient, ScriptedUpstream],
) -> None:
    client, upstream = smart_gw

    r_cheap = await client.post(
        "/v1/chat/completions",
        json={"model": "smart-chat", "messages": [{"role": "user", "content": "Hi!"}]},
    )
    assert r_cheap.status_code == 200
    assert r_cheap.headers["x-provider"] == "cheap-up"
    assert r_cheap.headers["x-route-tier"] == "cheap"
    assert r_cheap.headers["x-route-reason"] == "complexity_low"
    assert r_cheap.json()["choices"][0]["message"]["content"] == "cheap answer"

    r_strong = await client.post(
        "/v1/chat/completions",
        json={
            "model": "smart-chat",
            "messages": [
                {
                    "role": "user",
                    "content": "Debug this Python traceback and compare async solutions:\n"
                    "```python\nTraceback...\n```",
                }
            ],
        },
    )
    assert r_strong.status_code == 200
    assert r_strong.headers["x-provider"] == "strong-up"
    assert r_strong.headers["x-route-tier"] == "strong"
    assert r_strong.headers["x-route-reason"] == "complexity_high"
    assert upstream.cheap_calls == 1
    assert upstream.strong_calls == 1

    metrics = (await client.get("/metrics")).text
    assert (
        'llmgw_routing_decisions_total{model="smart-chat",reason="complexity_low",tier="cheap"} 1.0'
        in metrics
    )
    assert (
        'llmgw_routing_decisions_total{model="smart-chat",'
        'reason="complexity_high",tier="strong"} 1.0'
    ) in metrics
    assert (
        'llmgw_estimated_cost_usd_total{model="smart-chat",provider="cheap-up",tier="cheap"}'
        in metrics
    )


async def test_provider_timeout_falls_back_and_trips_breaker_then_all_down_502(
    smart_gw: tuple[httpx.AsyncClient, ScriptedUpstream],
) -> None:
    client, upstream = smart_gw
    upstream.cheap_mode = "timeout"

    for _ in range(3):
        r = await client.post(
            "/v1/chat/completions",
            json={"model": "smart-chat", "messages": [{"role": "user", "content": "Hello"}]},
        )
        assert r.status_code == 200
        assert r.headers["x-provider"] == "strong-up"
        assert r.headers["x-route-reason"] == "tier_fallback"
        assert r.headers["x-fallbacks"] == "1"

    # Breaker opened after 2 timeouts -> 3rd call skipped cheap-up completely
    assert upstream.cheap_calls == 2
    assert upstream.strong_calls == 3

    # Now take down strong too -> 502 all_providers_failed
    upstream.strong_mode = "503"
    r_down = await client.post(
        "/v1/chat/completions",
        json={"model": "smart-chat", "messages": [{"role": "user", "content": "Hello"}]},
    )
    assert r_down.status_code == 502
    assert r_down.json()["error"]["code"] == "all_providers_failed"


async def test_concurrent_mixed_complexity_requests_and_rate_limit_boundary(
    clean_db: str, redis: object
) -> None:
    db = Database(clean_db)
    _, api_key = await db.create_key("tight-smart", rate_limit_rpm=1, burst=4)
    await db.close()

    upstream = ScriptedUpstream()
    cfg = Settings(
        _env_file=None,
        env="test",
        log_json=False,
        database_url=clean_db,
        redis_url=REDIS_URL,
        providers=[
            {
                "name": "cheap-up",
                "kind": "openai",
                "base_url": "https://cheap.test/v1",
                "upstream_model": "cheap-model",
            },
            {
                "name": "strong-up",
                "kind": "openai",
                "base_url": "https://strong.test/v1",
                "upstream_model": "strong-model",
            },
        ],
        routes={},
        smart_routes={"smart-chat": {"cheap": ["cheap-up"], "strong": ["strong-up"]}},
        cache_enabled=False,
    )
    services = Services.create(cfg, transport=httpx.MockTransport(upstream))
    app = create_app(cfg, services=services)
    async with (
        LifespanManager(app) as mgr,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mgr.app),
            base_url="http://gw",
            headers={"Authorization": f"Bearer {api_key}"},
        ) as client,
    ):
        reqs = [
            client.post(
                "/v1/chat/completions",
                json={
                    "model": "smart-chat",
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                "hi"
                                if i % 2 == 0
                                else "Architect and compare event-driven vs request-driven systems."
                            ),
                        }
                    ],
                },
            )
            for i in range(6)
        ]  # 6 distinct concurrent hits against burst=4
        resps = await asyncio.gather(*reqs)
        statuses = [r.status_code for r in resps]
        assert statuses.count(200) == 4
        assert statuses.count(429) == 2
        assert upstream.cheap_calls + upstream.strong_calls == 4
