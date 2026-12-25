# Engineering Notes & Bug Log

This file records bugs, edge cases, and fixes uncovered across Phases 0–3.

---

### 1. `HALF_OPEN` circuit breaker probe lock leak on coroutine cancellation (Phase 0 / Phase 2)
- **Symptom / Risk:** In `src/llm_gateway/circuit.py` and `src/llm_gateway/router.py`, `CircuitBreaker.allow()` sets `_probe_in_flight = True` in `HALF_OPEN` state before `Router.complete()` awaits `provider.complete(req)`. If the request task is cancelled (`asyncio.CancelledError`, e.g., client disconnect or shutdown) or raises an unexpected exception other than `ProviderError`, neither `record_success()` nor `record_failure()` ran—permanently wedging the breaker in `HALF_OPEN` with `_probe_in_flight = True`.
- **Fix:** Added `CircuitBreaker.release_probe()` in `src/llm_gateway/circuit.py` and a `except BaseException:` handler in `Router.complete()` (`src/llm_gateway/router.py`) that releases the probe lock and updates the `llmgw_circuit_state` gauge before re-raising.
- **Verification:** `tests/unit/test_smart_routing.py::test_half_open_probe_cancellation_does_not_leak_probe_lock`.

### 2. Unhandled `RedisError` on the `/v1/chat/completions` hot path (Phase 0 / Phase 1)
- **Symptom / Risk:** `routes.py` called `limiter.hit()`, `cache.get()`, and `cache.set()` without catching `redis.exceptions.RedisError`. A Redis outage or pool timeout produced an unhandled HTTP `500` instead of an OpenAI-formatted error or cache bypass.
- **Fix:** Wrapped `limiter.hit()` in `try/except RedisError`: fails closed with `503 redis_unavailable` (`GatewayError`) by default, or fails open when `LLMGW_RATE_LIMIT_FAIL_OPEN=true`. Wrapped exact and semantic cache lookups/writes in `try/except (RedisError, EmbedderError, ValueError)` so cache/embedder failures always fail open and increment `llmgw_redis_errors_total` / `llmgw_cache_total{result="error"}`.
- **Verification:** `tests/integration/test_semantic_cache.py::test_redis_down_fails_closed_by_default_and_open_when_configured`.

### 3. Overly strict opposite-word presence check in semantic guard (Phase 1)
- **Symptom:** `is_compatible()` originally checked `set(q_opp) != set(e_opp)`, rejecting genuine paraphrases like `"Write quicksort in Python"` vs `"Show me quicksort code in Python"` because `"write"` belongs to the `read`/`write` opposite group while `"show"` does not.
- **Fix:** Changed the opposite-group rule in `src/llm_gateway/cache.py` to reject only when **both** prompts contain a term from the same opposite group and select conflicting terms (e.g., `read` vs `write`, `enable` vs `disable`, `liveness` vs `readiness`, `quicksort` vs `mergesort`).
- **Verification:** `tests/unit/test_semantic_cache.py::test_hard_negative_compatibility_guard`.

### 4. Stale pointer in `SemanticCache.lookup` when response TTL expires first (Phase 1)
- **Symptom / Risk:** `SemanticCache` stores response bodies in `cache:sem:resp:{id}` and index vectors in `cache:sem:idx:{partition}`. Subsequent `store()` calls refresh the `idx` list TTL, so an older entry's `resp` key can expire while its index entry remains. Selecting only the single top-scoring ID before fetching `resp` could miss a valid second-best match.
- **Fix:** Sort all compatible candidates with `score >= threshold` descending and return the first whose `cache:sem:resp:{id}` key still exists in Redis.

### 5. Coroutine deduplication bug in concurrent rate-limit test (Phase 2)
- **Symptom:** Writing `[client.post(...), client.post(...)] * 3` inside `asyncio.gather(*reqs)` created only 2 coroutine objects repeated 3 times; Python 3.13's `asyncio.gather` deduplicated identical coroutine objects into 2 tasks instead of 6 concurrent HTTP requests, causing all 6 return slots to report `200` against `burst=4`.
- **Fix:** Replaced `* 3` with a list comprehension `[client.post(...) for i in range(6)]` in `tests/integration/test_smart_routing.py` and asserted `upstream.cheap_calls + upstream.strong_calls == 4` alongside `statuses.count(429) == 2`.

### 6. Overwritten `"delete"` opposite-group mapping in `cache.py` (Codex Review)
- **Symptom:** In `_OPPOSITE_GROUPS`, `"delete"` appeared in both `"crud": ("create", "delete")` and `"http_mut": ("put", "delete")`. A flat `dict[str, str]` comprehension caused `"http_mut"` to overwrite `"crud"`, silently dropping the `"create"` vs `"delete"` check.
- **Fix:** Changed `_OPPOSITE_GROUPS` to `dict[str, list[str]]` populated via `defaultdict(list)` so every word retains all of its conflict groups, and added regression cases (`Create a user account` vs `Delete a user account`, `PUT` vs `DELETE`) in `tests/unit/test_semantic_cache.py`.

### 7. Sentence-initial named entities omitted in `extract_signature` (Codex Review)
- **Symptom:** Skipping all `idx == 0` capitalized words in `extract_signature()` allowed sentence-initial proper nouns (e.g., `"Redis caching guide"` vs `"Memcached caching guide"`) to bypass the entity check.
- **Fix:** Added `_SENTENCE_STARTERS` so capitalized words at index `0` are captured as entities unless they are common question/command starters (or when all-uppercase acronyms). Added regression cases in `tests/unit/test_semantic_cache.py`.

### 8. Trailing assistant/tool context & cross-key semantic partitioning (Codex Review)
- **Symptom:** `semantic_partition_key` only hashed turns *before* the last user message (`messages[:last_user_idx]`), ignoring trailing `assistant`/`tool` messages, and did not namespace by API key—allowing cross-key semantic cache hits.
- **Fix:** Added `tenant_id` (`key:{key.id}`) and `suffix` (`messages[last_user_idx + 1:]`) to `semantic_partition_key()`, and restricted semantic lookup/store to requests ending with a `user` turn (`is_semantically_cacheable`). Added unit & integration tests verifying both.
