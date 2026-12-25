import asyncio

from redis.asyncio import Redis

from llm_gateway.ratelimit import TokenBucketLimiter


async def test_burst_then_reject_with_retry_after(redis: Redis) -> None:
    limiter = TokenBucketLimiter(redis)
    results = [await limiter.hit("k", rpm=60, burst=3) for _ in range(4)]
    assert [r.allowed for r in results] == [True, True, True, False]
    assert [r.remaining for r in results[:3]] == [2, 1, 0]
    assert results[3].retry_after_s == 1  # 60 rpm = one token per second


async def test_tokens_refill_over_time(redis: Redis) -> None:
    limiter = TokenBucketLimiter(redis)
    for _ in range(2):
        assert (await limiter.hit("k", rpm=600, burst=2)).allowed  # 10 tokens/s
    assert not (await limiter.hit("k", rpm=600, burst=2)).allowed
    await asyncio.sleep(0.25)
    assert (await limiter.hit("k", rpm=600, burst=2)).allowed


async def test_buckets_are_per_subject(redis: Redis) -> None:
    limiter = TokenBucketLimiter(redis)
    assert (await limiter.hit("a", rpm=1, burst=1)).allowed
    assert not (await limiter.hit("a", rpm=1, burst=1)).allowed
    assert (await limiter.hit("b", rpm=1, burst=1)).allowed


async def test_concurrent_requests_never_overspend(redis: Redis) -> None:
    """200 simultaneous hits on a bucket of 25 must admit exactly 25.

    A GET-then-SET implementation fails this; the Lua script is atomic.
    """
    limiter = TokenBucketLimiter(redis)
    results = await asyncio.gather(*(limiter.hit("hot", rpm=1, burst=25) for _ in range(200)))
    assert sum(r.allowed for r in results) == 25


async def test_idle_bucket_expires(redis: Redis) -> None:
    limiter = TokenBucketLimiter(redis)
    await limiter.hit("k", rpm=60, burst=5)
    ttl_ms = await redis.pttl("rl:k")
    assert 0 < ttl_ms <= 5_000 + 1_000
