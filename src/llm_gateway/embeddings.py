"""Text embedders for semantic caching (local feature-hashing or OpenAI-compatible HTTP)."""

from __future__ import annotations

import hashlib
import itertools
import math
import re
from collections.abc import Sequence
from typing import Protocol

import httpx

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class EmbedderError(Exception):
    """Raised when an embedding backend fails to produce a vector."""


class Embedder(Protocol):
    async def embed(self, text: str) -> list[float]: ...

    async def aclose(self) -> None: ...


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


class LocalHashEmbedder:
    """Zero-dependency deterministic embedder using signed feature hashing.

    Combines word unigrams, word bigrams, and character trigrams into a fixed-size
    L2-normalized vector. Useful for offline/test environments and low-latency
    lexical-similarity matching without heavyweight ML dependencies.
    """

    def __init__(self, dimension: int = 512) -> None:
        self.dimension = dimension

    async def embed(self, text: str) -> list[float]:
        return self.embed_sync(text)

    def embed_sync(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec

        weighted_features: list[tuple[str, float]] = [(f"w1:{tok}", 2.0) for tok in tokens]
        weighted_features.extend(
            (f"w2:{left}_{right}", 1.5) for left, right in itertools.pairwise(tokens)
        )
        normalized = " ".join(tokens)
        if len(normalized) >= 3:
            weighted_features.extend(
                (f"c3:{normalized[i : i + 3]}", 0.5) for i in range(len(normalized) - 2)
            )

        for feat, weight in weighted_features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if (digest[4] & 1) else -1.0
            vec[bucket] += sign * weight

        return _l2_normalize(vec)

    async def aclose(self) -> None:
        return None


class OpenAICompatEmbedder:
    """HTTP embedder calling an OpenAI-compatible ``POST /embeddings`` endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout_s: float = 5.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._model = model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers=headers,
            timeout=httpx.Timeout(timeout_s),
            transport=transport,
        )

    async def embed(self, text: str) -> list[float]:
        try:
            resp = await self._client.post(
                "/embeddings", json={"model": self._model, "input": text}
            )
        except httpx.TimeoutException as exc:
            raise EmbedderError("embedding request timed out") from exc
        except httpx.TransportError as exc:
            raise EmbedderError(f"embedding transport error: {type(exc).__name__}") from exc

        if resp.status_code >= 400:
            raise EmbedderError(f"embedding endpoint returned {resp.status_code}")

        try:
            payload = resp.json()
            raw_vec = payload["data"][0]["embedding"]
            if not isinstance(raw_vec, list) or not raw_vec:
                raise ValueError("empty embedding")
            return [float(x) for x in raw_vec]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise EmbedderError("invalid embedding response") from exc

    async def aclose(self) -> None:
        await self._client.aclose()
