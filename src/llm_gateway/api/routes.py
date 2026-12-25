from __future__ import annotations

import time

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from redis.exceptions import RedisError

from llm_gateway.api.deps import ApiKeyDep, ServicesDep
from llm_gateway.api.errors import GatewayError
from llm_gateway.cache import is_cacheable, is_semantically_cacheable
from llm_gateway.db import ApiKey, UsageRecord
from llm_gateway.embeddings import EmbedderError
from llm_gateway.log import get_logger
from llm_gateway.providers.base import ProviderError
from llm_gateway.router import AllProvidersFailedError, UnknownModelError
from llm_gateway.schemas import ChatRequest, ChatResponse, UsageSummary
from llm_gateway.services import Services

log = get_logger(__name__)
router = APIRouter()


@router.get("/healthz", include_in_schema=False)
async def healthz() -> dict[str, str]:
    """Liveness: the process is up. Deliberately checks no dependencies."""
    return {"status": "ok"}


@router.get("/readyz", include_in_schema=False)
async def readyz(services: ServicesDep) -> JSONResponse:
    """Readiness: Redis and Postgres both answer."""
    checks: dict[str, str] = {}
    try:
        await services.redis.ping()
        checks["redis"] = "ok"
    except Exception as exc:
        checks["redis"] = f"error: {type(exc).__name__}"
    try:
        await services.db.ping()
        checks["postgres"] = "ok"
    except Exception as exc:
        checks["postgres"] = f"error: {type(exc).__name__}"
    ready = all(v == "ok" for v in checks.values())
    return JSONResponse({"ready": ready, "checks": checks}, status_code=200 if ready else 503)


@router.get("/metrics", include_in_schema=False)
async def metrics(services: ServicesDep) -> PlainTextResponse:
    return PlainTextResponse(
        generate_latest(services.metrics.registry), media_type=CONTENT_TYPE_LATEST
    )


@router.get("/v1/models")
async def list_models(services: ServicesDep, _: ApiKeyDep) -> dict[str, object]:
    return {
        "object": "list",
        "data": [{"id": m, "object": "model"} for m in services.router.models()],
    }


@router.get("/v1/usage", response_model=UsageSummary)
async def usage(services: ServicesDep, key: ApiKeyDep) -> UsageSummary:
    summary = await services.db.usage_summary(key)
    return UsageSummary(key_name=key.name, **summary)


@router.post("/v1/chat/completions", response_model=ChatResponse)
async def chat_completions(
    request: Request,
    req: ChatRequest,
    response: Response,
    services: ServicesDep,
    key: ApiKeyDep,
) -> ChatResponse:
    started = time.perf_counter()
    m = services.metrics
    if req.stream:
        raise GatewayError(
            400, "Streaming is not supported yet", "invalid_request_error", "stream_unsupported"
        )

    rpm = key.rate_limit_rpm or services.settings.default_rate_limit_rpm
    burst = key.burst or services.settings.default_burst
    try:
        rl = await services.limiter.hit(f"key:{key.id}", rpm=rpm, burst=burst)
    except RedisError as exc:
        m.redis_errors.labels("ratelimit").inc()
        log.warning("ratelimit_redis_error", error=str(exc), key_id=key.id)
        if not services.settings.rate_limit_fail_open:
            raise GatewayError(
                503,
                "Rate limiter temporarily unavailable",
                "service_unavailable",
                "redis_unavailable",
            ) from None
        response.headers["X-RateLimit-Limit"] = str(burst)
        response.headers["X-RateLimit-Remaining"] = str(burst)
    else:
        response.headers["X-RateLimit-Limit"] = str(rl.limit)
        response.headers["X-RateLimit-Remaining"] = str(rl.remaining)
        if not rl.allowed:
            m.rate_limited.inc()
            m.requests.labels(req.model, "429").inc()
            await _record(services, key, req, None, 429, False, None, started)
            raise GatewayError(
                429,
                "Rate limit exceeded",
                "rate_limit_error",
                "rate_limited",
                headers={
                    "Retry-After": str(max(rl.retry_after_s, 1)),
                    "X-RateLimit-Limit": str(rl.limit),
                    "X-RateLimit-Remaining": "0",
                },
            )

    bypass_cache = "no-cache" in request.headers.get("cache-control", "").lower()
    use_cache = services.settings.cache_enabled and is_cacheable(req) and not bypass_cache
    sem_vector: list[float] | None = None
    sem_sig: dict[str, list[str]] | None = None

    if bypass_cache and services.settings.cache_enabled and is_cacheable(req):
        m.cache.labels("bypass").inc()
        response.headers["X-Cache"] = "BYPASS"
    elif use_cache:
        cached_resp: ChatResponse | None = None
        exact_t0 = time.perf_counter()
        try:
            cached_resp = await services.cache.get(req)
        except RedisError as exc:
            m.redis_errors.labels("cache_get").inc()
            m.cache.labels("error").inc()
            log.warning("exact_cache_get_failed", error=str(exc))
        finally:
            m.cache_lookup_seconds.labels("exact").observe(time.perf_counter() - exact_t0)

        if cached_resp is not None:
            m.cache.labels("hit").inc()
            response.headers["X-Cache"] = "HIT"
            response.headers["X-Cache-Tier"] = "exact"
            m.requests.labels(req.model, "200").inc()
            m.latency.labels(req.model, "true").observe(time.perf_counter() - started)
            await _record(services, key, req, None, 200, True, cached_resp, started)
            return cached_resp

        if services.semantic_cache is not None and is_semantically_cacheable(req):
            sem_t0 = time.perf_counter()
            try:
                sem_hit, sem_vector, sem_sig = await services.semantic_cache.lookup(
                    req, tenant_id=f"key:{key.id}"
                )
            except (RedisError, EmbedderError, ValueError) as exc:
                m.redis_errors.labels("semantic_cache_get").inc()
                m.cache.labels("error").inc()
                log.warning("semantic_cache_lookup_failed", error=str(exc))
                sem_hit = None
            finally:
                m.cache_lookup_seconds.labels("semantic").observe(time.perf_counter() - sem_t0)

            if sem_hit is not None:
                m.cache.labels("semantic_hit").inc()
                m.semantic_similarity.observe(sem_hit.similarity)
                response.headers["X-Cache"] = "HIT"
                response.headers["X-Cache-Tier"] = "semantic"
                response.headers["X-Cache-Similarity"] = f"{sem_hit.similarity:.4f}"
                m.requests.labels(req.model, "200").inc()
                m.latency.labels(req.model, "true").observe(time.perf_counter() - started)
                await _record(services, key, req, None, 200, True, sem_hit.response, started)
                return sem_hit.response

        m.cache.labels("miss").inc()
        response.headers["X-Cache"] = "MISS"

    try:
        result = await services.router.complete(req)
    except UnknownModelError:
        m.requests.labels("unknown", "404").inc()
        raise GatewayError(
            404,
            f"Model {req.model!r} is not routed by this gateway",
            "invalid_request_error",
            "model_not_found",
        ) from None
    except ProviderError as exc:  # non-retryable: the upstream rejected the request itself
        m.requests.labels(req.model, "400").inc()
        await _record(services, key, req, None, 400, False, None, started)
        raise GatewayError(400, str(exc), "invalid_request_error", "upstream_rejected") from None
    except AllProvidersFailedError as exc:
        m.requests.labels(req.model, "502").inc()
        await _record(services, key, req, None, 502, False, None, started)
        raise GatewayError(502, str(exc), "upstream_error", "all_providers_failed") from None

    if use_cache:
        try:
            await services.cache.set(req, result.response)
        except RedisError as exc:
            m.redis_errors.labels("cache_set").inc()
            log.warning("exact_cache_set_failed", error=str(exc))
        if services.semantic_cache is not None and sem_vector is not None and sem_sig is not None:
            try:
                await services.semantic_cache.store(
                    req, sem_vector, sem_sig, result.response, tenant_id=f"key:{key.id}"
                )
            except RedisError as exc:
                m.redis_errors.labels("semantic_cache_set").inc()
                log.warning("semantic_cache_store_failed", error=str(exc))

    response.headers["X-Provider"] = result.provider
    response.headers["X-Route-Tier"] = result.tier
    response.headers["X-Route-Reason"] = result.reason
    response.headers["X-Fallbacks"] = str(result.fallbacks)
    if result.complexity_score is not None:
        response.headers["X-Route-Score"] = f"{result.complexity_score:.4f}"

    m.requests.labels(req.model, "200").inc()
    m.latency.labels(req.model, "false").observe(time.perf_counter() - started)
    m.tokens.labels(req.model, "prompt").inc(result.response.usage.prompt_tokens)
    m.tokens.labels(req.model, "completion").inc(result.response.usage.completion_tokens)
    provider_cfg = next((p for p in services.settings.providers if p.name == result.provider), None)
    if provider_cfg is not None:
        cost = (
            result.response.usage.prompt_tokens / 1000.0
        ) * provider_cfg.input_cost_per_1k_usd + (
            result.response.usage.completion_tokens / 1000.0
        ) * provider_cfg.output_cost_per_1k_usd
        if cost > 0:
            m.estimated_cost_usd.labels(req.model, result.provider, result.tier).inc(cost)
    await _record(services, key, req, result.provider, 200, False, result.response, started)
    return result.response


async def _record(
    services: Services,
    key: ApiKey,
    req: ChatRequest,
    provider: str | None,
    status: int,
    cached: bool,
    resp: ChatResponse | None,
    started: float,
) -> None:
    usage = resp.usage if resp is not None and not cached else None
    record = UsageRecord(
        api_key_id=key.id,
        model=req.model,
        provider=provider,
        status_code=status,
        cached=cached,
        prompt_tokens=usage.prompt_tokens if usage else 0,
        completion_tokens=usage.completion_tokens if usage else 0,
        latency_ms=int((time.perf_counter() - started) * 1000),
    )
    try:
        await services.db.record_usage(record)
    except Exception:
        log.exception("usage_record_failed", key_id=key.id)
