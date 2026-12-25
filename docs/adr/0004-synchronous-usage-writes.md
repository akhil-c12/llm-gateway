# ADR 0004: Write usage records synchronously, and never fail the request on it

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Every request (including cache hits, 429s and upstream failures) produces a
usage record for per-key reporting. The write could be inline, fire-and-forget,
or go through a queue.

## Decision

Insert the row inline, after the response is computed, inside a `try/except`
that logs and swallows errors. Accounting problems never turn a successful
completion into an error for the client.

## Alternatives

- **Background task / fire-and-forget:** lower latency, but records in flight
  are lost on shutdown, and the write isn't bounded by request backpressure.
- **Queue (Redis Streams / Kafka) + consumer:** best for very high throughput
  and for billing-grade guarantees. It adds a component to run and monitor.

## Consequences

- Adds one single-row INSERT to each request, which is small next to the
  latency of an upstream LLM call. It hasn't been benchmarked here.
- A Postgres outage means missing usage rows (logged as `usage_record_failed`),
  not failed requests. For billing-grade accounting, move to a queue with
  at-least-once delivery (roadmap).
