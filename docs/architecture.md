# Architecture

```mermaid
flowchart LR
    C[Client<br/>OpenAI SDK / curl] -->|POST /v1/chat/completions<br/>Bearer key| GW

    subgraph GW[llm-gateway replica]
        A[Auth<br/>SHA-256 key lookup] --> RL[Rate limiter<br/>token bucket]
        RL --> CA{Cacheable?<br/>temperature = 0}
        CA -->|exact hit| RESP[Response]
        CA -->|exact miss| SC{Semantic cache<br/>+ guard}
        SC -->|semantic hit| RESP
        SC -->|miss / no| R[Smart / Static Router<br/>complexity scorer]
        R -->|cheap or strong| B1[Breaker: primary] --> P1[Provider]
        R -.fallback.-> B2[Breaker: secondary / cross-tier] --> P2[Provider]
        P1 --> RESP
        P2 --> RESP
        RESP --> U[Usage record]
    end

    RL <-->|Lua script| REDIS[(Redis)]
    CA <-->|GET / SET + TTL| REDIS
    SC <-->|Index list + resp TTL| REDIS
    A --> PG[(Postgres)]
    U --> PG
    P1 -->|HTTPS| UP1[[Upstream LLM API]]
    P2 -->|HTTPS| UP2[[Another upstream]]
    PROM[Prometheus] -->|/metrics| GW
```

## Request path

1. **Auth:** the bearer key is hashed (SHA-256) and looked up in Postgres. Only
   hashes are stored. The plaintext is shown once by `llm-gateway create-key`.
2. **Rate limit:** an atomic Lua token bucket in Redis, per key, using Redis's
   clock ([ADR 0001](adr/0001-redis-token-bucket-in-lua.md)). Responses carry
   `X-RateLimit-Limit` / `-Remaining`. A 429 adds `Retry-After`. If Redis is
   unavailable, the gateway fails closed (`503 redis_unavailable`) by default or
   fails open when `LLMGW_RATE_LIMIT_FAIL_OPEN=true`.
3. **Two-tier cache:** only `temperature == 0` non-streaming requests are
   cached ([ADR 0002](adr/0002-cache-only-deterministic-requests.md)), unless
   `Cache-Control: no-cache` is sent:
   - **Exact tier (`cache:chat:<sha256>`):** canonical JSON hash lookup first.
   - **Semantic tier (`cache:sem:idx:<partition>`):** partitioned by
     `(tenant_key, model, temperature, max_tokens, top_p, surrounding_turns)`
     for requests ending with a `user` turn. Uses cosine
     similarity from `LocalHashEmbedder` (zero-dependency default) or
     `OpenAICompatEmbedder` (`POST /embeddings`), gated by a structural
     hard-negative compatibility guard (numbers, negations, opposite pairs,
     entities/identifiers). Cache/embedder errors fail open so traffic still
     reaches providers.
4. **Route (Static + Complexity-Aware):**
   - `LLMGW_ROUTES` maps a model name to an ordered provider chain.
   - `LLMGW_SMART_ROUTES` scores prompt complexity (`score_complexity`) using
     context length/turns, code/traceback patterns, reasoning keywords,
     multi-question/output budget, and system prompt presence. Prompts below
     `complexity_threshold` route to `cheap` providers first; prompts at or above
     route to `strong` providers first, with optional cross-tier fallback.
   - Each provider sits behind an in-process `CircuitBreaker`
     ([ADR 0003](adr/0003-in-process-circuit-breaker.md)) with cancellation-safe
     half-open probe release.
5. **Account:** one usage row per request, written inline inside a `try/except`
   so accounting errors never fail the client ([ADR 0004](adr/0004-synchronous-usage-writes.md)).

## Modules

| Module | Responsibility |
|---|---|
| `config.py` | Typed settings from `LLMGW_*` env vars (`routes`, `smart_routes`, semantic cache, pricing) |
| `ratelimit.py` | Lua token bucket |
| `embeddings.py` | `LocalHashEmbedder` (zero-dependency feature hashing) and `OpenAICompatEmbedder` (HTTP) |
| `cache.py` | Exact canonical-hash cache, partitioned `SemanticCache`, and hard-negative guard |
| `circuit.py` | Breaker state machine with injectable clock and cancellation-safe probe release |
| `router.py` | Complexity scorer, smart/static provider chains, fallback, breaker bookkeeping, metrics |
| `providers/` | `OpenAICompatProvider` (httpx) and deterministic `FakeProvider` |
| `db.py` | SQLAlchemy 2 async models, key hashing, usage aggregation |
| `services.py` | Builds long-lived clients once (bounded Redis pool, DB engine, embedder, providers) |
| `api/` | FastAPI routes, auth dependency, OpenAI-style errors |
| `app.py` | App factory, lifespan (startup and graceful shutdown), request-ID middleware |

## Operations

- **Health:** `/healthz` (liveness, no dependency checks) and `/readyz` (Redis + Postgres, 503 when either is down).
- **Metrics:** requests by model/status, latency histogram, cache hits/misses/errors, semantic similarity & lookup latency, routing tier decisions, complexity scores, fallbacks, estimated USD cost, tokens, rate-limited count, Redis errors, and breaker state.
- **Logs:** structured JSON on stdout with `request_id`.
- **Migrations:** Alembic (`alembic upgrade head`).
