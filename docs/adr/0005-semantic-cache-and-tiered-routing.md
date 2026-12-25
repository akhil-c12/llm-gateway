# ADR 0005: Redis-Backed Semantic Cache with Guardrails & Complexity-Tiered Routing

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

Exact-match caching only handles byte-identical `temperature == 0` requests (ADR 0002), and static routes map each model name to a single fallback list. To improve cache hit rates and cost efficiency:
1. A semantic cache that improves hit rates on paraphrased prompts without silently answering *similar-looking but different* questions (e.g., `"capital of France"` vs `"capital of Germany"`, `"order 1042"` vs `"order 1043"`).
2. A cost-aware router that sends simple prompts to a cheap model and complex prompts to a strong model while preserving per-tier and cross-tier circuit-breaker fallback.

## Decisions & Alternatives

### 1. Semantic Cache (`cache.py`, `embeddings.py`)
- **Chosen:** Two-tier lookup (exact SHA-256 first, then Redis-backed semantic similarity list partitioned by `{model, temperature, max_tokens, top_p, prior_turns}`), paired with a structural hard-negative compatibility guard (`numbers`, `negations`, `opposite_groups`, `entities/identifiers`) and a pluggable `Embedder` (`LocalHashEmbedder` zero-dependency default + `OpenAICompatEmbedder` HTTP client).
- **Alternative rejected:** In-process FAISS + `sentence-transformers`. Rejected because it adds heavy ML runtime dependencies and breaks horizontal scaling across stateless gateway replicas.
- **Trade-off:** Linear scan over up to `semantic_cache_max_entries` (default 200) per partition in Redis; O(N) in Python, replaceable later with Redis Stack HNSW or `pgvector`.

### 2. Cheap vs Strong Routing (`router.py`)
- **Chosen:** Deterministic sub-millisecond heuristic `score_complexity(req)` combining context length/turns, code/traceback regexes, reasoning keywords, multi-question/output budget, and system prompt presence. `SmartRouteConfig` picks `cheap` vs `strong` chains and optionally falls back across tiers (`fallback_across_tiers=True`) through existing `CircuitBreaker`s.
- **Alternative rejected:** Secondary LLM/embedding classifier call on every request, which adds 50–300 ms latency and defeats cost savings on short prompts.
- **Trade-off:** Heuristic keywords can misclassify terse queries without signal words; threshold (`complexity_threshold`) is configurable per smart route.
