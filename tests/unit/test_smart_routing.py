from __future__ import annotations

import asyncio

import pytest
from pydantic import ValidationError

from llm_gateway.circuit import CircuitBreaker, State
from llm_gateway.config import Settings, SmartRouteConfig
from llm_gateway.metrics import Metrics
from llm_gateway.providers import FakeProvider, ProviderError
from llm_gateway.router import AllProvidersFailedError, Router, score_complexity
from llm_gateway.schemas import ChatRequest, ChatResponse


class FailingProvider:
    def __init__(self, name: str, *, retryable: bool = True) -> None:
        self.name = name
        self.calls = 0
        self.retryable = retryable

    async def complete(self, req: ChatRequest) -> ChatResponse:
        self.calls += 1
        raise ProviderError(f"{self.name} down", retryable=self.retryable, status_code=503)

    async def aclose(self) -> None:
        return None


class CancellableProvider:
    def __init__(self, name: str) -> None:
        self.name = name
        self.fail_with_cancel = False

    async def complete(self, req: ChatRequest) -> ChatResponse:
        if self.fail_with_cancel:
            raise asyncio.CancelledError()
        return await FakeProvider(self.name).complete(req)

    async def aclose(self) -> None:
        return None


def make_req(content: str, **kw: object) -> ChatRequest:
    base: dict[str, object] = {
        "model": "smart-chat",
        "messages": [{"role": "user", "content": content}],
    }
    base.update(kw)
    return ChatRequest.model_validate(base)


def build_smart_router(
    providers: dict[str, object],
    *,
    cheap: list[str],
    strong: list[str],
    threshold: float = 0.5,
    fallback_across_tiers: bool = True,
    breaker_threshold: int = 2,
) -> tuple[Router, dict[str, CircuitBreaker], Metrics]:
    breakers = {n: CircuitBreaker(breaker_threshold, 60.0) for n in providers}
    metrics = Metrics()
    smart = {
        "smart-chat": SmartRouteConfig(
            cheap=cheap,
            strong=strong,
            complexity_threshold=threshold,
            fallback_across_tiers=fallback_across_tiers,
        )
    }
    router = Router(providers, {}, breakers, metrics, smart_routes=smart)  # type: ignore[arg-type]
    return router, breakers, metrics


def test_complexity_scoring_separates_simple_and_complex_prompts() -> None:
    simple = score_complexity(make_req("What is the capital of France?"))
    code = score_complexity(
        make_req("Debug this traceback:\n```python\nZeroDivisionError: division by zero\n```")
    )
    architect = score_complexity(
        make_req(
            "Compare token bucket vs sliding log trade-offs and design a distributed architecture."
        )
    )
    assert simple.score < 0.5
    assert code.score >= 0.5
    assert architect.score >= 0.5


def test_smart_route_config_validation() -> None:
    with pytest.raises(ValidationError, match="unknown providers"):
        Settings(
            _env_file=None,
            providers=[{"name": "fake", "kind": "fake"}],
            routes={},
            smart_routes={"auto": {"cheap": ["fake"], "strong": ["missing"]}},
        )

    with pytest.raises(ValidationError, match="cannot appear in both"):
        Settings(
            _env_file=None,
            providers=[{"name": "fake", "kind": "fake"}],
            routes={"auto": ["fake"]},
            smart_routes={"auto": {"cheap": ["fake"], "strong": ["fake"]}},
        )


async def test_smart_router_routes_simple_to_cheap_and_complex_to_strong() -> None:
    cheap = FakeProvider("cheap")
    strong = FakeProvider("strong")
    router, _, _ = build_smart_router(
        {"cheap": cheap, "strong": strong}, cheap=["cheap"], strong=["strong"]
    )

    r_simple = await router.complete(make_req("Hi there"))
    assert r_simple.provider == "cheap"
    assert r_simple.tier == "cheap"
    assert r_simple.reason == "complexity_low"
    assert r_simple.fallbacks == 0

    r_complex = await router.complete(
        make_req("Analyze and compare B-trees vs LSM-trees and design a storage engine.")
    )
    assert r_complex.provider == "strong"
    assert r_complex.tier == "strong"
    assert r_complex.reason == "complexity_high"
    assert r_complex.fallbacks == 0


async def test_smart_router_falls_back_within_tier_then_across_tiers() -> None:
    c1 = FailingProvider("cheap-1")
    c2 = FakeProvider("cheap-2")
    s1 = FakeProvider("strong-1")
    router, _, _ = build_smart_router(
        {"cheap-1": c1, "cheap-2": c2, "strong-1": s1},
        cheap=["cheap-1", "cheap-2"],
        strong=["strong-1"],
    )

    res = await router.complete(make_req("Hello"))
    assert res.provider == "cheap-2"
    assert res.tier == "cheap"
    assert res.reason == "complexity_low"
    assert res.fallbacks == 1

    # Now fail both cheap providers -> falls back to strong tier
    c2_bad = FailingProvider("cheap-2")
    router2, _, _ = build_smart_router(
        {"cheap-1": FailingProvider("cheap-1"), "cheap-2": c2_bad, "strong-1": s1},
        cheap=["cheap-1", "cheap-2"],
        strong=["strong-1"],
    )
    res2 = await router2.complete(make_req("Hello"))
    assert res2.provider == "strong-1"
    assert res2.tier == "strong"
    assert res2.reason == "tier_fallback"
    assert res2.fallbacks == 2


async def test_smart_router_respects_fallback_across_tiers_false() -> None:
    router, _, _ = build_smart_router(
        {"cheap": FailingProvider("cheap"), "strong": FakeProvider("strong")},
        cheap=["cheap"],
        strong=["strong"],
        fallback_across_tiers=False,
    )
    with pytest.raises(AllProvidersFailedError):
        await router.complete(make_req("Hello"))


async def test_non_retryable_error_stops_smart_fallback() -> None:
    strong = FailingProvider("strong")
    router, _, _ = build_smart_router(
        {"cheap": FailingProvider("cheap", retryable=False), "strong": strong},
        cheap=["cheap"],
        strong=["strong"],
    )
    with pytest.raises(ProviderError):
        await router.complete(make_req("Hello"))
    assert strong.calls == 0


async def test_half_open_probe_cancellation_does_not_leak_probe_lock() -> None:
    clock_now = [0.0]
    prov = CancellableProvider("flaky")
    breaker = CircuitBreaker(1, 10.0, clock=lambda: clock_now[0])
    router = Router({"flaky": prov}, {"m": ["flaky"]}, {"flaky": breaker}, Metrics())

    # Trip breaker to OPEN
    breaker.record_failure()
    assert breaker.state is State.OPEN

    # Advance clock to HALF_OPEN, cancel the in-flight probe
    clock_now[0] = 10.0
    prov.fail_with_cancel = True
    with pytest.raises(asyncio.CancelledError):
        await router.complete(make_req("hi", model="m"))

    # Next caller MUST still be able to run a probe and close the breaker
    prov.fail_with_cancel = False
    res = await router.complete(make_req("hi", model="m"))
    assert res.provider == "flaky"
    assert State(breaker.state) is State.CLOSED
