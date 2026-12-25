# ADR 0001: Rate limit with a token bucket in Redis, as one Lua script

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

The gateway runs as several stateless replicas behind a Service. A per-key limit
must hold across all of them, allow short bursts (a client sending a few
requests at once is normal) and stay correct under concurrent requests.

## Options

| Option | Problem |
|---|---|
| In-process limiter per replica | The effective limit becomes N × limit and changes as the HPA scales. |
| Fixed window counter (`INCR` + `EXPIRE`) | Allows 2× the limit across a window boundary. No burst control. |
| Sliding log (sorted set of timestamps) | Exact, but memory grows with the limit (one entry per request). |
| **Token bucket in Redis via Lua** | Constant memory per key (two fields), smooth refill, explicit burst size. |

## Decision

One Lua script (`ratelimit.py`) reads the bucket, refills it from elapsed time,
consumes a token and writes it back. Redis runs scripts atomically, so there's
no read-modify-write race between replicas. The script uses Redis's own clock
(`TIME`), so replicas with skewed clocks still agree on how much a bucket has
refilled. Idle buckets expire once they would be full again.

## Consequences

- Correct under concurrency: an integration test fires 200 simultaneous
  requests at a bucket of 25 and asserts exactly 25 are admitted.
- One Redis round trip per request. Redis becomes a hard dependency of the hot
  path, and `/readyz` reports not-ready when it's unreachable.
- If Redis is down, requests fail instead of being let through unlimited. For a
  paid upstream, failing closed is the safer default. Failing open would be a
  config flag (roadmap).
- Limits are per request, not per token. Token-based budgets are on the roadmap.
