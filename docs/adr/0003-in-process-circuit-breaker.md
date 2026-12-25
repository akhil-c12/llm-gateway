# ADR 0003: Keep circuit-breaker state in-process, per replica

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

When an upstream provider degrades, sending it every request makes things
worse: each call waits for a timeout before falling back. A breaker stops
calling a failing provider for a while and lets a single probe through to
check whether it has recovered.

## Options

| | In-process (chosen) | Shared state in Redis |
|---|---|---|
| Extra latency | None | One more Redis call per provider attempt |
| Failure detection | Each replica trips on its own after N failures | All replicas trip together |
| Failure modes | None new | A Redis problem now also breaks routing |
| Complexity | ~70 lines, tested with a fake clock | Distributed state, races on half-open probes |

## Decision

One `CircuitBreaker` per provider per replica: closed → open after N
consecutive retryable failures → half-open after a timeout, which allows exactly
one probe → closed on success, or open again on failure. Only *retryable*
errors (timeouts, connection errors, 429/5xx) count. A 400 means the request was
bad, not the provider, so it doesn't trip the breaker.

## Consequences

- With R replicas and threshold N, a dead provider costs up to R × N slow
  requests before every replica has tripped. That's a small, bounded cost for
  the simplicity.
- Breaker state is exported as `llmgw_circuit_state{provider}`, so the
  per-replica view is visible in Prometheus.
- If many replicas ever make that cost significant, the breaker can become a
  shared store behind the same `allow()` / `record_*()` interface.
