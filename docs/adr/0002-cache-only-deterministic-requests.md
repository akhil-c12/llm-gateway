# ADR 0002: Cache only deterministic requests, keyed by a canonical hash

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Identical prompts are common (retries, evaluations, templated system prompts),
and every upstream call costs money and latency. But a cache that returns a
stored answer when the client asked for sampling silently changes the API's
semantics.

## Decision

- Cache only when `temperature == 0` and the request isn't streaming.
- Key = SHA-256 of the canonical JSON (sorted keys, fixed separators) of every
  field that affects the answer: `model`, `messages`, `temperature`,
  `max_tokens`, `top_p`. Unrelated fields (for example `user`) and field order
  don't change the key. Unit tests cover both.
- Store the full response in Redis with a TTL. A hit returns `X-Cache: HIT`.
- Cached responses are recorded in usage with `cached=true` and **zero tokens**,
  so usage reports reflect what was actually sent upstream.

## Alternatives

- **Semantic cache (embedding similarity):** higher hit rate, but it can return
  an answer to a *different* question. It needs an embedding model and a
  per-use-case threshold. Out of scope for a general gateway.
- **Cache everything:** rejected, because it breaks sampling semantics.

## Consequences

- Even `temperature=0` isn't bit-for-bit deterministic on every provider. The
  cache makes repeated answers consistent, which is usually what callers want.
- A model upgrade behind the same model name keeps serving old answers until
  the TTL expires. Keep the TTL short or include a version in the route name.
