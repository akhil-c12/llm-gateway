"""Per-key token-bucket rate limiting in Redis.

The whole read-refill-consume step runs in one Lua script, so concurrent
requests across any number of gateway replicas can't over-spend a bucket
(no read-modify-write race between round trips).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from redis.asyncio import Redis

# KEYS[1] = bucket key
# ARGV = capacity, refill_per_ms, cost
# Time comes from the Redis server (TIME), so replicas with skewed clocks
# still agree on how much a bucket has refilled.
# Returns {allowed (0/1), tokens_left (floor), retry_after_ms}
TOKEN_BUCKET_LUA = """
local key      = KEYS[1]
local capacity = tonumber(ARGV[1])
local rate     = tonumber(ARGV[2])
local cost     = tonumber(ARGV[3])
local t        = redis.call('TIME')
local now      = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)

local state  = redis.call('HMGET', key, 'tokens', 'ts')
local tokens = tonumber(state[1])
local ts     = tonumber(state[2])
if tokens == nil then
  tokens = capacity
  ts = now
end

local elapsed = math.max(0, now - ts)
tokens = math.min(capacity, tokens + elapsed * rate)

local allowed = 0
local retry_after = 0
if tokens >= cost then
  tokens = tokens - cost
  allowed = 1
else
  retry_after = math.ceil((cost - tokens) / rate)
end

redis.call('HSET', key, 'tokens', tokens, 'ts', now)
-- Idle buckets expire once they would be full again anyway.
redis.call('PEXPIRE', key, math.ceil(capacity / rate) + 1000)
return {allowed, math.floor(tokens), retry_after}
"""


@dataclass(frozen=True, slots=True)
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    retry_after_s: int


class TokenBucketLimiter:
    """Bucket of ``burst`` tokens refilled at ``rpm`` tokens per minute."""

    def __init__(self, redis: Redis, prefix: str = "rl") -> None:
        self._redis = redis
        self._prefix = prefix
        self._script = redis.register_script(TOKEN_BUCKET_LUA)

    async def hit(self, subject: str, rpm: int, burst: int) -> RateLimitResult:
        refill_per_ms = rpm / 60_000
        allowed, remaining, retry_ms = await self._script(
            keys=[f"{self._prefix}:{subject}"],
            args=[burst, refill_per_ms, 1],
        )
        return RateLimitResult(
            allowed=bool(allowed),
            limit=burst,
            remaining=int(remaining),
            retry_after_s=math.ceil(int(retry_ms) / 1000),
        )
