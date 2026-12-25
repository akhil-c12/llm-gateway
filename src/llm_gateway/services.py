"""Long-lived clients shared by all requests, created once in the app lifespan."""

from __future__ import annotations

from dataclasses import dataclass, field

import httpx
from redis.asyncio import BlockingConnectionPool, Redis

from llm_gateway.cache import ResponseCache, SemanticCache
from llm_gateway.circuit import CircuitBreaker
from llm_gateway.config import Settings
from llm_gateway.db import Database
from llm_gateway.embeddings import Embedder, LocalHashEmbedder, OpenAICompatEmbedder
from llm_gateway.metrics import Metrics
from llm_gateway.providers import FakeProvider, OpenAICompatProvider, Provider
from llm_gateway.ratelimit import TokenBucketLimiter
from llm_gateway.router import Router


def make_redis(url: str, max_connections: int = 50, timeout_s: float = 5.0) -> Redis:
    pool = BlockingConnectionPool.from_url(
        url, max_connections=max_connections, timeout=timeout_s, decode_responses=True
    )
    return Redis(connection_pool=pool)


def build_embedder(
    settings: Settings, transport: httpx.AsyncBaseTransport | None = None
) -> Embedder:
    if settings.semantic_embedder_kind == "openai":
        assert settings.semantic_embedder_base_url is not None
        return OpenAICompatEmbedder(
            base_url=settings.semantic_embedder_base_url,
            model=settings.semantic_embedder_model,
            api_key=(
                settings.semantic_embedder_api_key.get_secret_value()
                if settings.semantic_embedder_api_key
                else None
            ),
            timeout_s=settings.semantic_embedder_timeout_s,
            transport=transport,
        )
    return LocalHashEmbedder()


def build_providers(
    settings: Settings, transport: httpx.AsyncBaseTransport | None = None
) -> dict[str, Provider]:
    providers: dict[str, Provider] = {}
    for cfg in settings.providers:
        if cfg.kind == "fake":
            providers[cfg.name] = FakeProvider(cfg.name)
        else:
            assert cfg.base_url is not None  # enforced by ProviderConfig
            providers[cfg.name] = OpenAICompatProvider(
                name=cfg.name,
                base_url=cfg.base_url,
                api_key=cfg.api_key.get_secret_value() if cfg.api_key else None,
                timeout_s=cfg.timeout_s,
                upstream_model=cfg.upstream_model,
                transport=transport,
            )
    return providers


@dataclass
class Services:
    settings: Settings
    db: Database
    redis: Redis
    limiter: TokenBucketLimiter
    cache: ResponseCache
    semantic_cache: SemanticCache | None
    embedder: Embedder | None
    router: Router
    metrics: Metrics
    providers: dict[str, Provider] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        settings: Settings,
        metrics: Metrics | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        embedder: Embedder | None = None,
    ) -> Services:
        """``transport`` lets tests point OpenAI-compatible providers at a stub."""
        metrics = metrics or Metrics()
        redis = make_redis(
            settings.redis_url, settings.redis_max_connections, settings.redis_pool_timeout_s
        )
        providers = build_providers(settings, transport)
        breakers = {
            name: CircuitBreaker(
                settings.breaker_failure_threshold, settings.breaker_reset_timeout_s
            )
            for name in providers
        }
        for name in providers:
            metrics.breaker_state.labels(name).set(0)
        sem_embedder: Embedder | None = None
        semantic_cache: SemanticCache | None = None
        if settings.cache_enabled and settings.semantic_cache_enabled:
            sem_embedder = embedder or build_embedder(settings, transport)
            semantic_cache = SemanticCache(
                redis=redis,
                embedder=sem_embedder,
                threshold=settings.semantic_cache_threshold,
                max_entries=settings.semantic_cache_max_entries,
                ttl_s=settings.cache_ttl_s,
                guard_enabled=settings.semantic_cache_guard_enabled,
            )
        return cls(
            settings=settings,
            db=Database(settings.database_url),
            redis=redis,
            limiter=TokenBucketLimiter(redis),
            cache=ResponseCache(redis, settings.cache_ttl_s),
            semantic_cache=semantic_cache,
            embedder=sem_embedder,
            router=Router(
                providers,
                settings.routes,
                breakers,
                metrics,
                smart_routes=settings.smart_routes,
            ),
            metrics=metrics,
            providers=providers,
        )

    async def close(self) -> None:
        for p in self.providers.values():
            await p.aclose()
        if self.embedder is not None:
            await self.embedder.aclose()
        await self.redis.aclose()
        await self.db.close()
