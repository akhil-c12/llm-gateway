"""Prometheus metrics. Labels are kept low-cardinality (no API keys, no prompts)."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram


class Metrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        self.requests = Counter(
            "llmgw_requests_total",
            "Chat completion requests by outcome",
            ["model", "status"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "llmgw_request_duration_seconds",
            "End-to-end chat completion latency",
            ["model", "cached"],
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
            registry=self.registry,
        )
        self.provider_calls = Counter(
            "llmgw_provider_calls_total",
            "Upstream provider calls by result",
            ["provider", "result"],
            registry=self.registry,
        )
        self.cache = Counter(
            "llmgw_cache_total", "Cache lookups", ["result"], registry=self.registry
        )
        self.semantic_similarity = Histogram(
            "llmgw_semantic_cache_similarity",
            "Cosine similarity of semantic cache hits",
            buckets=(0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99, 1.0),
            registry=self.registry,
        )
        self.cache_lookup_seconds = Histogram(
            "llmgw_cache_lookup_duration_seconds",
            "Cache lookup latency by tier",
            ["tier"],
            buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25),
            registry=self.registry,
        )
        self.redis_errors = Counter(
            "llmgw_redis_errors_total",
            "Redis errors encountered on the hot path",
            ["operation"],
            registry=self.registry,
        )
        self.rate_limited = Counter(
            "llmgw_rate_limited_total", "Requests rejected by rate limiting", registry=self.registry
        )
        self.tokens = Counter(
            "llmgw_tokens_total",
            "Tokens processed (as reported by providers)",
            ["model", "kind"],
            registry=self.registry,
        )
        self.breaker_state = Gauge(
            "llmgw_circuit_state",
            "Circuit breaker state per provider (0=closed, 1=open, 2=half-open)",
            ["provider"],
            registry=self.registry,
        )
        self.routing_decisions = Counter(
            "llmgw_routing_decisions_total",
            "Routing tier decisions",
            ["model", "tier", "reason"],
            registry=self.registry,
        )
        self.routing_complexity = Histogram(
            "llmgw_routing_complexity_score",
            "Computed prompt complexity score for smart-routed requests",
            ["model"],
            buckets=(0.0, 0.15, 0.3, 0.5, 0.7, 0.85, 1.0),
            registry=self.registry,
        )
        self.provider_fallbacks = Counter(
            "llmgw_provider_fallbacks_total",
            "Fallbacks triggered from one provider to the next",
            ["model", "from_provider", "to_provider"],
            registry=self.registry,
        )
        self.estimated_cost_usd = Counter(
            "llmgw_estimated_cost_usd_total",
            "Estimated upstream token cost in USD",
            ["model", "provider", "tier"],
            registry=self.registry,
        )
