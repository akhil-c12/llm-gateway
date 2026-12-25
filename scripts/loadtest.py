"""Async HTTP load test for llm-gateway (uses existing httpx + asyncio).

Measures throughput (req/s), latency percentiles (p50/p95/p99), exact vs
semantic cache hit ratio, smart-routing tier split (cheap vs strong), and
rate-limit / error rates against a live gateway instance.

Example:
    uv run python scripts/loadtest.py --base-url http://127.0.0.1:8080 \\
        --api-key "$KEY" --model smart-chat --requests 300 --concurrency 20
"""

from __future__ import annotations

import argparse
import asyncio
import os
import random
import statistics
import time
from collections import Counter

import httpx

EXACT_PROMPTS = [
    "What is the capital of France?",
    "Define idempotency in HTTP APIs.",
    "What is a token bucket rate limiter?",
]

PARAPHRASE_SEEDS = [
    ("How do I reset my password?", "how do i reset my password"),
    ("What is a circuit breaker pattern?", "what is a circuit breaker pattern"),
]

COMPLEX_PROMPTS = [
    "Compare Redis token bucket vs sliding log trade-offs and design a multi-region gateway.",
    (
        "Debug this Python traceback and optimize the query:\n"
        "```python\nTraceback (most recent call last)\n```"
    ),
    "Analyze and architect a fault-tolerant distributed cache with step by step reasoning.",
]


def percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, round((pct / 100.0) * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def build_payload(idx: int, model: str, rng: random.Random) -> dict[str, object]:
    bucket = rng.random()
    if bucket < 0.25:
        content = rng.choice(EXACT_PROMPTS)
        temp = 0
    elif bucket < 0.45:
        seed, para = rng.choice(PARAPHRASE_SEEDS)
        content = seed if idx % 2 == 0 else para
        temp = 0
    elif bucket < 0.75:
        content = f"Give a one-line summary for item {idx}"
        temp = 0
    else:
        content = f"{rng.choice(COMPLEX_PROMPTS)} (case {idx})"
        temp = 0
    return {
        "model": model,
        "temperature": temp,
        "messages": [{"role": "user", "content": content}],
    }


async def run_load(
    base_url: str,
    api_key: str,
    model: str,
    total_requests: int,
    concurrency: int,
    seed: int,
) -> None:
    rng = random.Random(seed)  # noqa: S311 - synthetic load-test traffic mix
    sem = asyncio.Semaphore(concurrency)
    statuses: Counter[int] = Counter()
    cache_tiers: Counter[str] = Counter()
    route_tiers: Counter[str] = Counter()
    latencies_ms: list[float] = []

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    limits = httpx.Limits(max_connections=concurrency + 10, max_keepalive_connections=concurrency)

    async with httpx.AsyncClient(
        base_url=base_url, headers=headers, timeout=30.0, limits=limits
    ) as client:
        # Warm seed prompts so paraphrase hits can happen deterministically
        for seed_prompt, _ in PARAPHRASE_SEEDS:
            await client.post(
                "/v1/chat/completions",
                json={
                    "model": model,
                    "temperature": 0,
                    "messages": [{"role": "user", "content": seed_prompt}],
                },
            )

        async def one(i: int) -> None:
            payload = build_payload(i, model, rng)
            async with sem:
                t0 = time.perf_counter()
                resp = await client.post("/v1/chat/completions", json=payload)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                statuses[resp.status_code] += 1
                if resp.status_code == 200:
                    xcache = resp.headers.get("x-cache", "NONE")
                    xtier = resp.headers.get("x-cache-tier")
                    cache_tiers[f"{xcache}:{xtier}" if xtier else xcache] += 1
                    rt = resp.headers.get("x-route-tier")
                    if rt:
                        route_tiers[rt] += 1

        t_start = time.perf_counter()
        await asyncio.gather(*(one(i) for i in range(total_requests)))
        elapsed = time.perf_counter() - t_start

    latencies_ms.sort()
    rps = total_requests / elapsed if elapsed > 0 else 0.0
    print(f"Target:        {base_url} (model={model})")
    print(f"Requests:      {total_requests} (concurrency={concurrency})")
    print(f"Duration:      {elapsed:.3f}s")
    print(f"Throughput:    {rps:.2f} req/s")
    print(f"Statuses:      {dict(statuses)}")
    print(
        "Latency (ms):  "
        f"p50={percentile(latencies_ms, 50):.2f} "
        f"p95={percentile(latencies_ms, 95):.2f} "
        f"p99={percentile(latencies_ms, 99):.2f} "
        f"mean={statistics.mean(latencies_ms):.2f}"
    )
    print(f"Cache split:   {dict(cache_tiers)}")
    print(f"Routing split: {dict(route_tiers)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Load test llm-gateway")
    parser.add_argument("--base-url", default=os.environ.get("BASE_URL", "http://127.0.0.1:8080"))
    parser.add_argument("--api-key", default=os.environ.get("API_KEY", ""))
    parser.add_argument("--model", default=os.environ.get("MODEL", "smart-chat"))
    parser.add_argument("--requests", type=int, default=int(os.environ.get("REQUESTS", "300")))
    parser.add_argument("--concurrency", type=int, default=int(os.environ.get("CONCURRENCY", "20")))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.api_key:
        raise SystemExit("--api-key or API_KEY is required")
    asyncio.run(
        run_load(
            args.base_url, args.api_key, args.model, args.requests, args.concurrency, args.seed
        )
    )


if __name__ == "__main__":
    main()
