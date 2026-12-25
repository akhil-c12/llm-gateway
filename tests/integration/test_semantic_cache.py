from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
import pytest
from asgi_lifespan import LifespanManager

from llm_gateway.app import create_app
from llm_gateway.config import Settings
from llm_gateway.db import Database
from llm_gateway.embeddings import Embedder
from llm_gateway.schemas import ChatRequest
from llm_gateway.services import Services
from tests.integration.conftest import REDIS_URL


class CountingEmbedder(Embedder):
    """Deterministic test embedder that mimics dense-embedding collisions on hard negatives."""

    def __init__(self) -> None:
        self.calls = 0

    async def embed(self, text: str) -> list[float]:
        self.calls += 1
        lower = text.lower()
        # Intentionally map paraphrases AND hard negatives into the SAME high-similarity
        # embedding neighborhood to verify that the hard-negative guard still rejects
        # mismatched answers (France vs Germany, order 1042 vs 1043, enable vs disable).
        if "capital" in lower or "france" in lower or "germany" in lower:
            if "city" in lower:
                return [0.97, 0.24, 0.0]
            if "germany" in lower:
                return [0.98, 0.20, 0.0]  # cosine > 0.98 with France!
            return [1.0, 0.0, 0.0]
        if "order" in lower:
            return [0.0, 1.0, 0.0]
        if "dark mode" in lower:
            return [0.0, 0.0, 1.0]
        return [0.33, 0.33, 0.88]

    async def aclose(self) -> None:
        return None


@asynccontextmanager
async def _open_client(
    db_url: str,
    *,
    key_name: str = "sem-test",
    embedder: Embedder | None = None,
    **overrides: object,
) -> AsyncIterator[httpx.AsyncClient]:
    db = Database(db_url)
    _, api_key = await db.create_key(key_name)
    await db.close()

    base: dict[str, object] = {
        "_env_file": None,
        "env": "test",
        "log_json": False,
        "database_url": db_url,
        "redis_url": REDIS_URL,
        "providers": [{"name": "fake", "kind": "fake"}],
        "routes": {"fake-model": ["fake"]},
        "default_rate_limit_rpm": 600,
        "default_burst": 50,
        "semantic_cache_enabled": True,
        "semantic_cache_threshold": 0.90,
    }
    base.update(overrides)
    cfg = Settings(**base)  # type: ignore[arg-type]
    services = Services.create(cfg, embedder=embedder)
    app = create_app(cfg, services=services)
    async with (
        LifespanManager(app) as mgr,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mgr.app),
            base_url="http://gw",
            headers={"Authorization": f"Bearer {api_key}"},
        ) as client,
    ):
        yield client


@pytest.fixture
async def sem_gateway(
    clean_db: str, redis: object
) -> AsyncIterator[tuple[httpx.AsyncClient, CountingEmbedder]]:
    embedder = CountingEmbedder()
    async with _open_client(clean_db, embedder=embedder) as client:
        yield client, embedder


async def test_semantic_hit_and_hard_negative_rejection(
    sem_gateway: tuple[httpx.AsyncClient, CountingEmbedder],
) -> None:
    client, embedder = sem_gateway

    # 1. Seed cache with France capital question
    r1 = await client.post(
        "/v1/chat/completions",
        json={
            "model": "fake-model",
            "temperature": 0,
            "messages": [{"role": "user", "content": "What is the capital of France?"}],
        },
    )
    assert r1.status_code == 200
    assert r1.headers["x-cache"] == "MISS"

    # 2. Paraphrase hits semantic cache (even though exact key differs)
    r2 = await client.post(
        "/v1/chat/completions",
        json={
            "model": "fake-model",
            "temperature": 0,
            "messages": [{"role": "user", "content": "Which city is the capital of France?"}],
        },
    )
    assert r2.status_code == 200
    assert r2.headers["x-cache"] == "HIT"
    assert r2.headers["x-cache-tier"] == "semantic"
    assert float(r2.headers["x-cache-similarity"]) >= 0.90
    assert r2.json()["choices"][0]["message"]["content"] == "echo: What is the capital of France?"

    # 3. Hard negative: Germany has cosine > 0.98 in CountingEmbedder, MUST miss!
    r3 = await client.post(
        "/v1/chat/completions",
        json={
            "model": "fake-model",
            "temperature": 0,
            "messages": [{"role": "user", "content": "What is the capital of Germany?"}],
        },
    )
    assert r3.status_code == 200
    assert r3.headers["x-cache"] == "MISS"
    assert r3.json()["choices"][0]["message"]["content"] == "echo: What is the capital of Germany?"

    # 4. Hard negative: order 1042 vs 1043 (identical embedding vector [0, 1, 0])
    await client.post(
        "/v1/chat/completions",
        json={
            "model": "fake-model",
            "temperature": 0,
            "messages": [{"role": "user", "content": "Status of order 1042"}],
        },
    )
    r_order = await client.post(
        "/v1/chat/completions",
        json={
            "model": "fake-model",
            "temperature": 0,
            "messages": [{"role": "user", "content": "Status of order 1043"}],
        },
    )
    assert r_order.headers["x-cache"] == "MISS"
    assert r_order.json()["choices"][0]["message"]["content"] == "echo: Status of order 1043"

    # 5. Hard negative: enable vs disable (identical embedding vector [0, 0, 1])
    await client.post(
        "/v1/chat/completions",
        json={
            "model": "fake-model",
            "temperature": 0,
            "messages": [{"role": "user", "content": "How do I enable dark mode?"}],
        },
    )
    r_toggle = await client.post(
        "/v1/chat/completions",
        json={
            "model": "fake-model",
            "temperature": 0,
            "messages": [{"role": "user", "content": "How do I disable dark mode?"}],
        },
    )
    assert r_toggle.headers["x-cache"] == "MISS"
    assert (
        r_toggle.json()["choices"][0]["message"]["content"] == "echo: How do I disable dark mode?"
    )

    # 6. Cache-Control: no-cache bypasses both caches
    r_bypass = await client.post(
        "/v1/chat/completions",
        headers={"Cache-Control": "no-cache"},
        json={
            "model": "fake-model",
            "temperature": 0,
            "messages": [{"role": "user", "content": "What is the capital of France?"}],
        },
    )
    assert r_bypass.headers["x-cache"] == "BYPASS"

    # Metrics recorded semantic_hit and similarity histogram
    metrics = (await client.get("/metrics")).text
    assert 'llmgw_cache_total{result="semantic_hit"} 1.0' in metrics
    assert "llmgw_semantic_cache_similarity_count 1.0" in metrics
    assert embedder.calls >= 6


async def test_redis_down_fails_closed_by_default_and_open_when_configured(
    clean_db: str,
) -> None:
    # Closed (default): returns clean 503 OpenAI-style error instead of crashing 500
    async with _open_client(
        clean_db,
        key_name="sem-closed",
        redis_url="redis://localhost:1/0",
        redis_pool_timeout_s=0.2,
        rate_limit_fail_open=False,
    ) as client_closed:
        r = await client_closed.post(
            "/v1/chat/completions",
            json={
                "model": "fake-model",
                "temperature": 0,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "redis_unavailable"

    # Fail-open rate limiter + cache: provider still answers 200 OK
    async with _open_client(
        clean_db,
        key_name="sem-open",
        redis_url="redis://localhost:1/0",
        redis_pool_timeout_s=0.2,
        rate_limit_fail_open=True,
    ) as client_open:
        r = await client_open.post(
            "/v1/chat/completions",
            json={
                "model": "fake-model",
                "temperature": 0,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        assert r.headers["x-provider"] == "fake"
        metrics = (await client_open.get("/metrics")).text
        assert 'llmgw_redis_errors_total{operation="ratelimit"} 1.0' in metrics
        assert 'llmgw_redis_errors_total{operation="cache_get"} 1.0' in metrics
        assert 'llmgw_redis_errors_total{operation="semantic_cache_get"} 1.0' in metrics
        assert 'llmgw_cache_total{result="error"} 2.0' in metrics


async def test_concurrent_requests_with_semantic_cache(
    sem_gateway: tuple[httpx.AsyncClient, CountingEmbedder],
) -> None:
    client, _ = sem_gateway
    await client.post(
        "/v1/chat/completions",
        json={
            "model": "fake-model",
            "temperature": 0,
            "messages": [{"role": "user", "content": "What is the capital of France?"}],
        },
    )
    req = ChatRequest.model_validate(
        {
            "model": "fake-model",
            "temperature": 0,
            "messages": [{"role": "user", "content": "Which city is the capital of France?"}],
        }
    ).model_dump()
    responses = await asyncio.gather(
        *(client.post("/v1/chat/completions", json=req) for _ in range(10))
    )
    assert all(r.status_code == 200 for r in responses)
    assert all(r.headers["x-cache"] == "HIT" for r in responses)
    assert all(r.headers["x-cache-tier"] == "semantic" for r in responses)


async def test_local_hash_embedder_end_to_end_paraphrases_vs_hard_negatives(
    clean_db: str, redis: object
) -> None:
    async with _open_client(
        clean_db,
        key_name="sem-local",
        semantic_cache_enabled=True,
        semantic_cache_threshold=0.80,
    ) as client:
        seed = await client.post(
            "/v1/chat/completions",
            json={
                "model": "fake-model",
                "temperature": 0,
                "messages": [{"role": "user", "content": "How do I reset my password?"}],
            },
        )
        assert seed.headers["x-cache"] == "MISS"

        # Punctuation / casing paraphrase hits semantic tier
        paraphrase = await client.post(
            "/v1/chat/completions",
            json={
                "model": "fake-model",
                "temperature": 0,
                "messages": [{"role": "user", "content": "how do i reset my password"}],
            },
        )
        assert paraphrase.headers["x-cache"] == "HIT"
        assert paraphrase.headers["x-cache-tier"] == "semantic"

        # Hard negative & unrelated queries MUST miss
        for diff_prompt in (
            "How do I delete my password?",
            "What is the capital of France?",
        ):
            miss = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "fake-model",
                    "temperature": 0,
                    "messages": [{"role": "user", "content": diff_prompt}],
                },
            )
            assert miss.headers["x-cache"] == "MISS"


async def test_semantic_cache_is_isolated_per_api_key(clean_db: str, redis: object) -> None:
    db = Database(clean_db)
    _, key_a = await db.create_key("tenant-a")
    _, key_b = await db.create_key("tenant-b")
    await db.close()

    cfg = Settings(
        _env_file=None,
        env="test",
        log_json=False,
        database_url=clean_db,
        redis_url=REDIS_URL,
        providers=[{"name": "fake", "kind": "fake"}],
        routes={"fake-model": ["fake"]},
        semantic_cache_enabled=True,
        semantic_cache_threshold=0.80,
    )
    services = Services.create(cfg)
    app = create_app(cfg, services=services)
    async with (
        LifespanManager(app) as mgr,
        httpx.AsyncClient(transport=httpx.ASGITransport(app=mgr.app), base_url="http://gw") as c,
    ):
        r1 = await c.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key_a}"},
            json={
                "model": "fake-model",
                "temperature": 0,
                "messages": [{"role": "user", "content": "How do I reset my password?"}],
            },
        )
        assert r1.headers["x-cache"] == "MISS"

        # Tenant B asking a paraphrase MUST NOT receive Tenant A's semantic entry
        r2 = await c.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key_b}"},
            json={
                "model": "fake-model",
                "temperature": 0,
                "messages": [{"role": "user", "content": "how do i reset my password"}],
            },
        )
        assert r2.headers["x-cache"] == "MISS"
