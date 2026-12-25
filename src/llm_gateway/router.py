"""Route requests through static or complexity-tiered provider chains with fallback."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from llm_gateway.circuit import CircuitBreaker
from llm_gateway.config import SmartRouteConfig
from llm_gateway.log import get_logger
from llm_gateway.metrics import Metrics
from llm_gateway.providers.base import Provider, ProviderError, ProviderResult
from llm_gateway.schemas import ChatRequest

log = get_logger(__name__)

_CODE_OR_TRACE_RE = re.compile(
    r"```|traceback\b|exception\b|\bselect\s+.+\s+from\b|\b(def|class|async\s+def|import)\s+\w+",
    re.IGNORECASE | re.DOTALL,
)
_REASONING_RE = re.compile(
    r"\b(analyze|analyse|architect|architecture|compare|debug|derive|design|evaluate|"
    r"explain why|implement|optimize|prove|refactor|step by step|trade-?off|trade-?offs)\b",
    re.IGNORECASE,
)


class UnknownModelError(Exception):
    pass


class AllProvidersFailedError(Exception):
    def __init__(self, attempts: list[str]) -> None:
        super().__init__("all providers failed: " + "; ".join(attempts))
        self.attempts = attempts


@dataclass(frozen=True, slots=True)
class ComplexityAssessment:
    score: float
    signals: tuple[str, ...]


def score_complexity(req: ChatRequest) -> ComplexityAssessment:
    """Fast deterministic complexity scorer returning a [0.0, 1.0] score."""
    score = 0.0
    signals: list[str] = []

    full_text = "\n".join(m.content for m in req.messages)
    total_chars = len(full_text)
    turns = len(req.messages)

    if total_chars >= 1200 or turns >= 6:
        score += 0.35
        signals.append("long_context")
    elif total_chars >= 400 or turns >= 4:
        score += 0.20
        signals.append("medium_context")
    elif total_chars >= 180:
        score += 0.10
        signals.append("moderate_length")

    if _CODE_OR_TRACE_RE.search(full_text):
        score += 0.35
        signals.append("code_or_trace")

    reasoning_hits = {m.group(0).lower() for m in _REASONING_RE.finditer(full_text)}
    if len(reasoning_hits) >= 2:
        score += 0.50
        signals.append("multi_reasoning")
    elif len(reasoning_hits) == 1:
        score += 0.25
        signals.append("reasoning_keyword")

    if full_text.count("?") >= 2 or (req.max_tokens is not None and req.max_tokens >= 1000):
        score += 0.15
        signals.append("multi_part_or_long_output")

    if any(m.role == "system" and m.content.strip() for m in req.messages):
        score += 0.10
        signals.append("system_prompt")

    return ComplexityAssessment(score=min(1.0, round(score, 4)), signals=tuple(signals))


class Router:
    def __init__(
        self,
        providers: Mapping[str, Provider],
        routes: Mapping[str, list[str]],
        breakers: Mapping[str, CircuitBreaker],
        metrics: Metrics,
        smart_routes: Mapping[str, SmartRouteConfig] | None = None,
    ) -> None:
        self._providers = providers
        self._routes = routes
        self._smart_routes = smart_routes or {}
        self._breakers = breakers
        self._metrics = metrics

    def models(self) -> list[str]:
        return sorted(set(self._routes) | set(self._smart_routes))

    def _build_plan(self, req: ChatRequest) -> tuple[list[tuple[str, str]], str, float | None]:
        """Return ``(provider_tier_chain, initial_reason, complexity_score)``."""
        static_chain = self._routes.get(req.model)
        if static_chain is not None:
            return [(name, "direct") for name in static_chain], "static", None

        smart = self._smart_routes.get(req.model)
        if smart is None:
            raise UnknownModelError(req.model)

        assessment = score_complexity(req)
        self._metrics.routing_complexity.labels(req.model).observe(assessment.score)

        if assessment.score >= smart.complexity_threshold:
            primary_tier = "strong"
            reason = "complexity_high"
            ordered = [(p, "strong") for p in smart.strong]
            if smart.fallback_across_tiers:
                ordered.extend((p, "cheap") for p in smart.cheap)
        else:
            primary_tier = "cheap"
            reason = "complexity_low"
            ordered = [(p, "cheap") for p in smart.cheap]
            if smart.fallback_across_tiers:
                ordered.extend((p, "strong") for p in smart.strong)

        # Deduplicate providers while preserving first-seen tier priority.
        deduped: list[tuple[str, str]] = []
        seen: set[str] = set()
        for name, tier in ordered:
            if name not in seen:
                seen.add(name)
                deduped.append((name, tier))
        log.debug(
            "smart_route_selected",
            model=req.model,
            tier=primary_tier,
            score=assessment.score,
            signals=list(assessment.signals),
        )
        return deduped, reason, assessment.score

    async def complete(self, req: ChatRequest) -> ProviderResult:
        plan, initial_reason, complexity_score = self._build_plan(req)
        initial_tier = plan[0][1]

        attempts: list[str] = []
        prev_failed_provider: str | None = None
        for idx, (name, tier) in enumerate(plan):
            breaker = self._breakers[name]
            if not breaker.allow():
                attempts.append(f"{name}: circuit open")
                self._metrics.provider_calls.labels(name, "skipped_open").inc()
                prev_failed_provider = name
                continue

            if prev_failed_provider is not None:
                self._metrics.provider_fallbacks.labels(req.model, prev_failed_provider, name).inc()

            try:
                response = await self._providers[name].complete(req)
            except ProviderError as exc:
                if exc.retryable:
                    breaker.record_failure()
                else:
                    # The request itself is bad; the provider is healthy.
                    breaker.record_success()
                self._publish_state(name)
                self._metrics.provider_calls.labels(name, "error").inc()
                log.warning("provider_failed", provider=name, error=str(exc))
                if not exc.retryable:
                    raise
                attempts.append(str(exc))
                prev_failed_provider = name
                continue
            except BaseException:
                # CancelledError or unexpected failure: don't leave HALF_OPEN probe locked.
                breaker.release_probe()
                self._publish_state(name)
                raise

            breaker.record_success()
            self._publish_state(name)
            self._metrics.provider_calls.labels(name, "ok").inc()

            reason = initial_reason if tier == initial_tier else "tier_fallback"
            self._metrics.routing_decisions.labels(req.model, tier, reason).inc()
            return ProviderResult(
                response=response,
                provider=name,
                tier=tier,
                reason=reason,
                complexity_score=complexity_score,
                fallbacks=idx,
            )

        raise AllProvidersFailedError(attempts)

    def _publish_state(self, name: str) -> None:
        self._metrics.breaker_state.labels(name).set(int(self._breakers[name].state))
