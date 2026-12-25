# llm-gateway

[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](pyproject.toml)

An OpenAI-compatible LLM gateway built on [`Amir-Inbar/llm-gateway`](https://github.com/Amir-Inbar/llm-gateway) (MIT), extended with **tenant-partitioned two-tier semantic caching** (with a hard-negative compatibility guard), **complexity-aware cheap/strong model routing with cross-tier fallback**, **cancellation-safe circuit breakers**, **Redis failure resilience**, **expanded Prometheus telemetry**, and a **reproducible load-test suite**.

---

## Table of Contents

- [Credits & Extensions](#credits--extensions)
- [High-Level Design (HLD)](#high-level-design-hld)
- [System Components](#system-components)
- [How the System Design Works](#how-the-system-design-works)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Observability & Metrics](#observability--metrics)
- [Measured Benchmarks & Tests](#measured-benchmarks--tests)
- [License](#license)

---

## Credits & Extensions

* **Base repository (MIT License):** [`Amir-Inbar/llm-gateway`](https://github.com/Amir-Inbar/llm-gateway) — FastAPI OpenAI-compatible gateway core, PostgreSQL SHA-256 API key auth & usage accounting, atomic Redis Lua token-bucket rate limiter, exact canonical-hash cache, in-process circuit breakers, Helm/Docker packaging, and ADRs 0001–0004.
* **Design references (architecture & testing patterns studied; no code copied):**
  * [`ajmalmansuri02/llm-gateway`](https://github.com/ajmalmansuri02/llm-gateway) — exact-before-semantic cache ordering, Redis-list semantic index across replicas, vector reuse on miss, `Cache-Control: no-cache` bypass, fallback headers, and k6 load-test pattern.
  * [`ammmanism/llm-gateway`](https://github.com/ammmanism/llm-gateway) — `(tenant, model, params)` cache partitioning, zero-ML-dependency hashing embedder fallback, and hard-negative threshold-sweep evaluation.

### Summary of Additions

1. **Two-Tier Partitioned Semantic Cache + Hard-Negative Guard** ([`cache.py`](src/llm_gateway/cache.py), [`embeddings.py`](src/llm_gateway/embeddings.py), [ADR 0005](docs/adr/0005-semantic-cache-and-tiered-routing.md))
   * Exact SHA-256 lookup first, followed on miss by Redis-backed cosine similarity search partitioned by `(tenant_key, model, temperature, max_tokens, top_p, surrounding_turns)`.
   * Zero-dependency `LocalHashEmbedder` default plus HTTP `OpenAICompatEmbedder` (`POST /embeddings`).
   * Structural hard-negative guard (`extract_signature` / `is_compatible`) preventing false semantic hits when prompts differ on numbers, negations, conflicting action/technical pairs (`create`/`delete`, `enable`/`disable`, `liveness`/`readiness`), or named entities/identifiers (`France` vs `Germany`).
   * Fail-open cache/embedder error handling and configurable `LLMGW_RATE_LIMIT_FAIL_OPEN` (`503 redis_unavailable` by default).
2. **Complexity-Aware Cheap vs Strong Routing + Circuit Breaker Fix** ([`router.py`](src/llm_gateway/router.py), [`circuit.py`](src/llm_gateway/circuit.py))
   * `LLMGW_SMART_ROUTES` maps a logical model name (e.g., `smart-chat`) to `cheap` and `strong` provider chains with `complexity_threshold` and `fallback_across_tiers`.
   * Deterministic `score_complexity()` evaluates context length/turns, code/traceback patterns, reasoning keywords, multi-part/output budget, and system prompts in sub-millisecond time.
   * Fixed `HALF_OPEN` probe lock leak on `asyncio.CancelledError` via `CircuitBreaker.release_probe()`.
   * Exposes `X-Route-Tier`, `X-Route-Reason`, `X-Route-Score`, `X-Fallbacks`, and optional per-provider USD token pricing metrics.
3. **Docker Demo Stack, Load Tests, Benchmarks & Bug Log**
   * Updated [`docker-compose.yml`](docker-compose.yml) and [`.env.example`](.env.example), plus [`scripts/loadtest.py`](scripts/loadtest.py), [`loadtest/k6-chat.js`](loadtest/k6-chat.js), [`scripts/semantic_sweep.py`](scripts/semantic_sweep.py), and [`NOTES.md`](NOTES.md).

---

## High-Level Design (HLD)

Each gateway instance is **stateless** and horizontally scalable behind a load balancer. Shared coordination state (rate-limit buckets, exact cache, semantic index) lives in **Redis**, durable identity and billing records live in **PostgreSQL**, and fast-fail circuit-breaker state lives **in-process** per replica to avoid extra network hops on the critical path.

```mermaid
flowchart TB
    Client["Clients & OpenAI SDKs"] -->|"HTTPS / POST /v1/chat/completions"| LB["Load Balancer / Ingress"]

    subgraph Replicas["Stateless Gateway Replicas (FastAPI + Uvicorn)"]
        GW1["Gateway Replica 1"]
        GW2["Gateway Replica N"]
    end

    LB --> GW1
    LB --> GW2

    subgraph SharedState["Shared State & Data Stores"]
        PG[("PostgreSQL\napi_keys + usage_records")]
        Redis[("Redis\nLua Token Bucket + Exact & Semantic Cache")]
    end

    GW1 <-->|"SHA-256 Auth + Usage INSERT"| PG
    GW2 <-->|"SHA-256 Auth + Usage INSERT"| PG
    GW1 <-->|"Atomic Lua RL + Cache GET/SET/LRANGE"| Redis
    GW2 <-->|"Atomic Lua RL + Cache GET/SET/LRANGE"| Redis

    subgraph Upstreams["Upstream Providers & Embeddings"]
        Cheap["Cheap Tier Providers\ne.g. gpt-4o-mini / local small"]
        Strong["Strong Tier Providers\ne.g. gpt-4o / reasoning"]
        Emb["Embedder\nLocalHashEmbedder or /v1/embeddings"]
    end

    GW1 -->|"Complexity < threshold"| Cheap
    GW1 -->|"Complexity >= threshold or fallback"| Strong
    GW1 -.->|"Optional HTTP embed"| Emb

    Prom["Prometheus"] -->|"/metrics scrape"| GW1
    Prom -->|"/metrics scrape"| GW2
```

---

## System Components

Inside each gateway replica, incoming requests traverse a decoupled pipeline wired once at startup in [`Services.create()`](src/llm_gateway/services.py):

```mermaid
flowchart LR
    Req["HTTP Request"] --> MW["Middleware\nX-Request-ID + structlog"]
    MW --> Auth["Auth Dependency\nBearer -> SHA-256 lookup"]
    Auth --> RL["TokenBucketLimiter\nRedis Lua + TIME"]
    RL --> Exact["Exact Cache\nSHA-256 canonical JSON"]
    Exact -->|"hit"| Resp["HTTP Response\nX-Cache + X-Route-*"]
    Exact -->|"miss"| Sem["Semantic Cache\nPartitioned cosine + Guard"]
    Sem -->|"hit"| Resp
    Sem -->|"miss"| Score["Complexity Scorer\nscore_complexity 0.0-1.0"]
    Score --> Plan["Smart / Static Router\nTiered chain + dedup"]
    Plan --> CB["Circuit Breakers\nCLOSED / OPEN / HALF_OPEN"]
    CB --> Prov["Providers\nOpenAICompat / Fake"]
    Prov -->|"success"| Write["Cache Store + Metrics\n+ Usage Record"]
    Write --> Resp
```

| Module | Component Role | Key Design Choice |
|---|---|---|
| [`app.py`](src/llm_gateway/app.py), [`log.py`](src/llm_gateway/log.py) | FastAPI app factory, lifespan, logging | Graceful shutdown drains in-flight requests before closing HTTP, Redis, and DB pools; JSON stdout logs carry `request_id`. |
| [`api/deps.py`](src/llm_gateway/api/deps.py), [`api/errors.py`](src/llm_gateway/api/errors.py) | Auth dependency & OpenAI error envelope | Plaintext keys are never stored; Bearer token is SHA-256 hashed and matched against active rows in `api_keys`. |
| [`ratelimit.py`](src/llm_gateway/ratelimit.py) | Distributed token bucket | Single atomic Redis Lua script using Redis `TIME` prevents read-modify-write races and clock skew across replicas ([ADR 0001](docs/adr/0001-redis-token-bucket-in-lua.md)). |
| [`embeddings.py`](src/llm_gateway/embeddings.py) | Vector generation | `Embedder` protocol with zero-dependency `LocalHashEmbedder` (512-dim unigrams/bigrams/char-3grams) and `OpenAICompatEmbedder`. |
| [`cache.py`](src/llm_gateway/cache.py) | Two-tier cache & guard | Exact SHA-256 tier first; semantic tier partitioned by `(tenant, model, params, context)` with structural guard against hard negatives. |
| [`router.py`](src/llm_gateway/router.py) | Complexity scoring & fallback | Hybrid heuristic scores prompts in `<0.1 ms`, orders `cheap` vs `strong` chains, supports cross-tier fallback, and deduplicates providers. |
| [`circuit.py`](src/llm_gateway/circuit.py) | Per-provider circuit breaker | In-process `CLOSED -> OPEN -> HALF_OPEN` state machine with single-probe concurrency gate and `release_probe()` cancellation safety. |
| [`providers/`](src/llm_gateway/providers) | Upstream adapters | `OpenAICompatProvider` (`httpx.AsyncClient` with `upstream_model` remapping and retry classification) + deterministic `FakeProvider`. |
| [`db.py`](src/llm_gateway/db.py), [`metrics.py`](src/llm_gateway/metrics.py) | Persistence & telemetry | Async SQLAlchemy 2 + Alembic migrations (`api_keys`, `usage_records`); bounded-cardinality Prometheus counters, gauges, and histograms. |

---

## How the System Design Works

### 1. End-to-End Request Lifecycle

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant G as Gateway API
    participant PG as Postgres
    participant R as Redis
    participant P1 as Cheap Provider
    participant P2 as Strong Provider

    C->>G: POST /v1/chat/completions (Bearer key, model=smart-chat)
    G->>PG: SELECT active key by sha256(token)
    PG-->>G: ApiKey (id, rpm, burst)
    G->>R: EVALSHA token_bucket(key, rpm, burst)
    R-->>G: allowed=1, remaining

    alt Cacheable (temperature=0, no Cache-Control: no-cache)
        G->>R: GET cache:chat:sha256(canonical_req)
        alt Exact Hit
            R-->>G: cached ChatResponse
            G->>PG: INSERT usage_records (cached=true, 0 tokens)
            G-->>C: 200 OK (X-Cache: HIT, X-Cache-Tier: exact)
        else Exact Miss and trailing role is user
            G->>R: LRANGE cache:sem:idx:partition(tenant, model, params, context)
            Note over G: Filter via is_compatible guard + cosine >= threshold
            alt Semantic Hit
                R-->>G: cached ChatResponse
                G->>PG: INSERT usage_records (cached=true, 0 tokens)
                G-->>C: 200 OK (X-Cache: HIT, X-Cache-Tier: semantic)
            end
        end
    end

    Note over G: Cache miss -> score_complexity(req)
    G->>P1: complete(req) [when score < threshold]
    alt Retryable error (timeout / 429 / 5xx)
        P1--xG: ProviderError(retryable=true)
        Note over G: breaker[P1].record_failure() -> fallback
        G->>P2: complete(req) [cross-tier fallback]
        P2-->>G: ChatResponse + usage
    else Success
        P1-->>G: ChatResponse + usage
    end

    G->>R: SET exact + pipeline(SET resp, LPUSH/LTRIM idx)
    G->>PG: INSERT usage_records (provider, tokens, latency_ms)
    G-->>C: 200 OK (X-Provider, X-Route-Tier, X-Route-Reason, X-Fallbacks)
```

### 2. Semantic Cache Safety (Partitioning + Hard-Negative Guard)

A naive vector cache breaks in two ways: **cross-context leakage** and **hard-negative collisions** (prompts with high cosine similarity that require completely different answers, such as `"What is the capital of France?"` vs `"What is the capital of Germany?"` or `"Status of order 1042"` vs `"Status of order 1043"`).

To stay safe without blocking paraphrased hits:
1. **Exact First:** Deterministic (`temperature == 0`, non-streaming) requests always check `cache:chat:<sha256>` first.
2. **Strict Partitioning:** Semantic entries are isolated under `semantic_partition_key(req, tenant_id=f"key:{key.id}")`, hashing the caller's API key ID, `model`, `temperature`, `max_tokens`, `top_p`, and all surrounding turns (`prefix` and `suffix`). Requests ending in `tool` or `assistant` turns skip semantic lookup (`is_semantically_cacheable`).
3. **Hard-Negative Compatibility Guard (`is_compatible`):** Before accepting any cosine candidate, the guard compares compact structural signatures and rejects if:
   * Numeric literals or versions differ (`1042` vs `1043`, `3.12` vs `3.13`).
   * Negation tokens differ (`delete` vs `do not delete`).
   * Mutually exclusive opposite terms conflict (`create`/`delete`, `enable`/`disable`, `liveness`/`readiness`, `quicksort`/`mergesort`, `undo`/`squash`, `put`/`delete`).
   * Named entities or code identifiers differ (`France` vs `Germany`, `Redis` vs `Memcached`, `get_user` vs `delete_user`).

### 3. Complexity-Tiered Routing & Circuit-Breaker State Machine

* **`score_complexity(req)`** computes a deterministic `[0.0, 1.0]` score from message character length and turn count, fenced code blocks / stack traces / SQL, reasoning keywords (`analyze`, `architect`, `compare`, `debug`, `design`, `optimize`, `prove`, `refactor`, `step by step`, `trade-off`), multiple questions or high `max_tokens`, and system prompt presence.
* **Provider Chain Ordering:** Requests below `complexity_threshold` try `cheap` providers first, then `strong` providers (when `fallback_across_tiers=true`), deduplicating providers in first-seen order. Requests at or above the threshold reverse the preference (`strong` first). Non-retryable `400`/`401` upstream errors stop immediately without falling back.
* **Cancellation-Safe Circuit Breakers:**

```mermaid
stateDiagram-v2
    [*] --> CLOSED
    CLOSED --> OPEN : "consecutive retryable failures >= threshold"
    OPEN --> HALF_OPEN : "elapsed >= reset_timeout_s"
    HALF_OPEN --> CLOSED : "single probe succeeds"
    HALF_OPEN --> OPEN : "probe fails with ProviderError"
    HALF_OPEN --> HALF_OPEN : "probe cancelled -> release_probe()"
```

---

## Quick Start

### Docker Compose (Zero Paid Keys Required)

```bash
docker compose up --build -d --wait
KEY=$(docker compose exec -T gateway llm-gateway create-key me | awk -F': ' '/shown once/{print $2}')

# 1. Simple prompt -> routed to cheap tier (fake-cheap)
curl -i -s localhost:8080/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"smart-chat","temperature":0,"messages":[{"role":"user","content":"How do I reset my password?"}]}'

# 2. Paraphrase -> served from semantic cache (X-Cache: HIT, X-Cache-Tier: semantic)
curl -i -s localhost:8080/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"smart-chat","temperature":0,"messages":[{"role":"user","content":"how do i reset my password"}]}'

# 3. Complex prompt -> routed to strong tier (fake-strong)
curl -i -s localhost:8080/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"smart-chat","temperature":0,"messages":[{"role":"user","content":"Compare Redis token bucket vs sliding log trade-offs and design a multi-region gateway."}]}'
```

### Local Development

```bash
uv sync
make migrate
KEY=$(uv run llm-gateway create-key dev --rpm 600 --burst 50 | awk -F': ' '/shown once/{print $2}')
make run
```

---

## Configuration

All settings use `LLMGW_*` environment variables (see [`.env.example`](.env.example)).

| Variable | Default | Description |
|---|---|---|
| `LLMGW_DATABASE_URL` | `postgresql+asyncpg://gateway:gateway@localhost:5432/gateway` | Postgres async connection URL |
| `LLMGW_REDIS_URL` | `redis://localhost:6379/0` | Redis URL for rate limiting and caches |
| `LLMGW_PROVIDERS` | `[{"name":"fake","kind":"fake"}]` | JSON list of providers (`openai` or `fake`, with optional `input_cost_per_1k_usd` / `output_cost_per_1k_usd`) |
| `LLMGW_ROUTES` | `{"fake-model":["fake"]}` | Static ordered provider fallback chains |
| `LLMGW_SMART_ROUTES` | `{}` | Map of model alias to `{"cheap":[...],"strong":[...],"complexity_threshold":0.5,"fallback_across_tiers":true}` |
| `LLMGW_CACHE_ENABLED` / `LLMGW_CACHE_TTL_S` | `true` / `3600` | Enable response caching and TTL |
| `LLMGW_SEMANTIC_CACHE_ENABLED` | `true` | Enable semantic similarity tier on exact miss |
| `LLMGW_SEMANTIC_CACHE_THRESHOLD` | `0.85` | Minimum cosine similarity (`0.0`–`1.0`) |
| `LLMGW_SEMANTIC_CACHE_MAX_ENTRIES` | `200` | Max semantic index entries scanned per partition |
| `LLMGW_SEMANTIC_CACHE_GUARD_ENABLED` | `true` | Enable hard-negative compatibility guard |
| `LLMGW_SEMANTIC_EMBEDDER_KIND` | `local` | `local` (`LocalHashEmbedder`) or `openai` (`OpenAICompatEmbedder`) |
| `LLMGW_SEMANTIC_EMBEDDER_BASE_URL` / `_MODEL` / `_API_KEY` | `None` / `text-embedding-3-small` / `None` | Settings for HTTP embedding endpoint when kind is `openai` |
| `LLMGW_DEFAULT_RATE_LIMIT_RPM` / `LLMGW_DEFAULT_BURST` | `60` / `10` | Default per-key token bucket rate and capacity |
| `LLMGW_RATE_LIMIT_FAIL_OPEN` | `false` | If `true`, allow requests when Redis is down; default returns `503 redis_unavailable` |
| `LLMGW_BREAKER_FAILURE_THRESHOLD` / `_RESET_TIMEOUT_S` | `5` / `30` | Consecutive retryable failures to trip circuit and reset wait |

---

## Observability & Metrics

Endpoints: `GET /healthz` (liveness), `GET /readyz` (Redis + Postgres), `GET /metrics` (Prometheus), `GET /v1/usage` (per-key usage totals).

| Metric | Type | Labels | Purpose |
|---|---|---|---|
| `llmgw_requests_total` | Counter | `model, status` | Request count by outcome |
| `llmgw_request_duration_seconds` | Histogram | `model, cached` | End-to-end latency |
| `llmgw_cache_total` | Counter | `result` | `hit`, `semantic_hit`, `miss`, `bypass`, `error` |
| `llmgw_semantic_cache_similarity` | Histogram | — | Cosine similarity on semantic hits |
| `llmgw_cache_lookup_duration_seconds` | Histogram | `tier` | Lookup latency (`exact`, `semantic`) |
| `llmgw_redis_errors_total` | Counter | `operation` | Hot-path Redis failures (`ratelimit`, `cache_get`, `semantic_cache_get`, `cache_set`, `semantic_cache_set`) |
| `llmgw_routing_decisions_total` | Counter | `model, tier, reason` | `cheap` / `strong` / `direct` selection and `tier_fallback` |
| `llmgw_routing_complexity_score` | Histogram | `model` | Prompt complexity score distribution |
| `llmgw_provider_calls_total` | Counter | `provider, result` | Upstream `ok`, `error`, `skipped_open` |
| `llmgw_provider_fallbacks_total` | Counter | `model, from_provider, to_provider` | Failover transitions |
| `llmgw_circuit_state` | Gauge | `provider` | `0=closed`, `1=open`, `2=half-open` |
| `llmgw_tokens_total` | Counter | `model, kind` | Prompt and completion tokens |
| `llmgw_estimated_cost_usd_total` | Counter | `model, provider, tier` | Estimated spend from configured token rates |
| `llmgw_rate_limited_total` | Counter | — | Requests rejected with `429` |

---

## Measured Benchmarks & Tests

> All measurements below were collected against a local gateway instance backed by real PostgreSQL and Valkey (Redis-compatible) using **`FakeProvider`** and **`LocalHashEmbedder`** (mock/local inference, zero paid API calls).

### 1. Semantic Cache Threshold Sweep

Command:
```bash
uv run python scripts/semantic_sweep.py
```

| Threshold | Paraphrase Hits | Hard-Negative False Positives | Unrelated False Positives |
|---:|---:|---:|---:|
| `0.75` | 7 / 9 | 1 / 10 | 0 / 3 |
| `0.80` | 7 / 9 | **0 / 10** | **0 / 3** |
| `0.85` | 7 / 9 | **0 / 10** | **0 / 3** |
| `0.90` | 7 / 9 | **0 / 10** | **0 / 3** |
| `0.95` | 7 / 9 | **0 / 10** | **0 / 3** |

*(The 2 missed paraphrases differ lexically under `LocalHashEmbedder`; `OpenAICompatEmbedder` handles synonyms while `is_compatible()` continues rejecting hard negatives.)*

### 2. Async Load Test (`FakeProvider` + `LocalHashEmbedder`)

Command:
```bash
uv run python scripts/loadtest.py --base-url http://127.0.0.1:8080 --api-key "$KEY" --model smart-chat --requests 300 --concurrency 20 --seed 42
```

* **Throughput:** `163.26 req/s` (`300` requests in `1.838s`, `{200: 300}`, `0` errors)
* **Latency:** `p50 = 110.83 ms`, `p95 = 169.10 ms`, `p99 = 198.03 ms`, `mean = 120.61 ms`
* **Cache split:** `108` exact hits, `28` semantic hits, `164` misses (`45.3%` combined cache hit rate)
* **Routing split (misses):** `89` `cheap`, `75` `strong`

### 3. Automated Test & Static Check Suite

```bash
make lint               # ruff check + ruff format --check
make typecheck          # mypy --strict
make test               # unit tests only (no services needed)
make test-integration   # 78 unit + integration tests against Postgres + Redis (96% coverage)
```

---

## License

[MIT](LICENSE) — original copyright Amir Inbar; extensions documented above and in [NOTES.md](NOTES.md).
