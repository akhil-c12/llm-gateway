"""Response caches: exact SHA-256 tier plus Redis-backed semantic similarity tier.

Exact caching runs first for deterministic (``temperature == 0``) non-streaming
requests. On an exact miss, ``SemanticCache`` can match paraphrased prompts in
the same ``(model, params, conversation_context)`` partition when cosine
similarity exceeds ``threshold`` and the hard-negative compatibility guard
agrees (rejecting mismatches in numbers, negations, opposite terms, or named
entities/identifiers).
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

from redis.asyncio import Redis

from llm_gateway.embeddings import Embedder, cosine_similarity
from llm_gateway.schemas import ChatRequest, ChatResponse

_NEGATIONS = frozenset(
    {
        "not",
        "no",
        "never",
        "without",
        "cannot",
        "can't",
        "cant",
        "don't",
        "dont",
        "won't",
        "wont",
        "isn't",
        "isnt",
        "aren't",
        "arent",
        "shouldn't",
        "shouldnt",
        "couldn't",
        "couldnt",
        "wouldn't",
        "wouldnt",
        "neither",
        "nor",
        "except",
        "unless",
    }
)

_OPPOSITE_PAIR_SPECS: dict[str, tuple[str, ...]] = {
    "toggle": ("enable", "disable"),
    "perm": ("allow", "deny"),
    "block": ("block", "unblock"),
    "crud": ("create", "delete"),
    "mod": ("add", "remove"),
    "run": ("start", "stop"),
    "crypto": ("encrypt", "decrypt"),
    "codec": ("encode", "decode"),
    "k8s_probe": ("liveness", "readiness"),
    "order": ("ascending", "descending"),
    "order_short": ("asc", "desc"),
    "bound": ("min", "max"),
    "bound_full": ("minimum", "maximum"),
    "time": ("before", "after"),
    "bool": ("true", "false"),
    "git_hist": ("undo", "squash"),
    "git_dir": ("push", "pull"),
    "io": ("read", "write"),
    "vis": ("public", "private"),
    "exec": ("sync", "async"),
    "exec_full": ("synchronous", "asynchronous"),
    "theme": ("light", "dark"),
    "axis": ("horizontal", "vertical"),
    "http_rw": ("get", "post"),
    "http_mut": ("put", "delete"),
    "join": ("inner", "outer"),
    "sort_alg": ("quicksort", "mergesort"),
}
_OPPOSITE_GROUPS: dict[str, list[str]] = defaultdict(list)
for _group, _words in _OPPOSITE_PAIR_SPECS.items():
    for _word in _words:
        _OPPOSITE_GROUPS[_word].append(_group)

_SENTENCE_STARTERS = frozenset(
    {
        "a",
        "an",
        "analyze",
        "analyse",
        "are",
        "call",
        "can",
        "compare",
        "could",
        "create",
        "debug",
        "define",
        "delete",
        "describe",
        "design",
        "did",
        "do",
        "does",
        "explain",
        "for",
        "give",
        "hello",
        "hi",
        "how",
        "implement",
        "in",
        "is",
        "list",
        "my",
        "on",
        "please",
        "send",
        "should",
        "show",
        "status",
        "summarize",
        "summarise",
        "tell",
        "the",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "would",
        "write",
        "your",
    }
)

_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_WORD_RE = re.compile(r"[A-Za-z0-9_']+")
_IDENT_RE = re.compile(r"\b[a-z]+_[a-z0-9_]+\b|\b[a-z]+[A-Z][A-Za-z0-9]*\b")


def is_cacheable(req: ChatRequest) -> bool:
    return req.temperature == 0 and not req.stream


def cache_key(req: ChatRequest) -> str:
    """Stable key over every field that affects the answer.

    ``sort_keys`` plus fixed separators makes the JSON canonical, so the same
    request always hashes the same regardless of client field order.
    """
    payload = req.model_dump(include={"model", "messages", "temperature", "max_tokens", "top_p"})
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return "cache:chat:" + hashlib.sha256(canonical.encode()).hexdigest()


def extract_last_user_prompt(req: ChatRequest) -> str:
    """Extract the final user message text used for semantic matching."""
    for msg in reversed(req.messages):
        if msg.role == "user":
            return msg.content
    return req.messages[-1].content


def is_semantically_cacheable(req: ChatRequest) -> bool:
    """Only cache semantic lookups when the final turn is a user prompt."""
    return is_cacheable(req) and req.messages[-1].role == "user"


def semantic_partition_key(req: ChatRequest, tenant_id: str | None = None) -> str:
    """Partition semantic lookups by tenant, model, params, and surrounding turns.

    Including ``tenant_id`` prevents cross-key leakage, and including both
    messages before and after the matched user turn ensures tool/assistant
    continuations never collide.
    """
    last_user_idx = next(
        (i for i in range(len(req.messages) - 1, -1, -1) if req.messages[i].role == "user"),
        len(req.messages) - 1,
    )
    prefix = [m.model_dump() for m in req.messages[:last_user_idx]]
    suffix = [m.model_dump() for m in req.messages[last_user_idx + 1 :]]
    payload = {
        "tenant": tenant_id or "",
        "model": req.model,
        "temperature": req.temperature,
        "max_tokens": req.max_tokens,
        "top_p": req.top_p,
        "prefix": prefix,
        "suffix": suffix,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def extract_signature(text: str) -> dict[str, list[str]]:
    """Extract compact structural guards (numbers, negations, opposites, entities)."""
    numbers = sorted(set(_NUMBER_RE.findall(text)))
    raw_words = _WORD_RE.findall(text)
    lower_words = [w.lower() for w in raw_words]

    negations = sorted({w for w in lower_words if w in _NEGATIONS})
    opposites = sorted(
        {f"{group}:{w}" for w in lower_words for group in _OPPOSITE_GROUPS.get(w, ())}
    )

    entities: set[str] = set()
    for idx, word in enumerate(raw_words):
        # Capitalized words signal proper nouns/entities; skip common sentence-initial words.
        if word != "I" and word[:1].isupper() and len(word) > 1:
            lower = word.lower()
            if idx > 0 or word.isupper() or lower not in _SENTENCE_STARTERS:
                entities.add(lower)
    for ident in _IDENT_RE.findall(text):
        entities.add(ident.lower())

    return {
        "numbers": numbers,
        "negations": negations,
        "opposites": opposites,
        "entities": sorted(entities),
        "tokens": sorted(set(lower_words)),
    }


def is_compatible(query_sig: dict[str, list[str]], entry_sig: dict[str, list[str]]) -> bool:
    """Reject semantically similar prompts that differ on answer-critical tokens."""
    if query_sig.get("numbers") != entry_sig.get("numbers"):
        return False
    if query_sig.get("negations") != entry_sig.get("negations"):
        return False

    q_opp = dict(item.split(":", 1) for item in query_sig.get("opposites", []))
    e_opp = dict(item.split(":", 1) for item in entry_sig.get("opposites", []))
    for group in set(q_opp) & set(e_opp):
        if q_opp[group] != e_opp[group]:
            return False

    q_tokens = set(query_sig.get("tokens", []))
    e_tokens = set(entry_sig.get("tokens", []))
    if not all(ent in e_tokens for ent in query_sig.get("entities", [])):
        return False
    return all(ent in q_tokens for ent in entry_sig.get("entities", []))


@dataclass(frozen=True, slots=True)
class CacheHit:
    response: ChatResponse
    tier: Literal["exact", "semantic"]
    similarity: float = 1.0


class ResponseCache:
    def __init__(self, redis: Redis, ttl_s: int) -> None:
        self._redis = redis
        self._ttl_s = ttl_s

    async def get(self, req: ChatRequest) -> ChatResponse | None:
        raw = await self._redis.get(cache_key(req))
        return ChatResponse.model_validate_json(raw) if raw else None

    async def set(self, req: ChatRequest, resp: ChatResponse) -> None:
        await self._redis.set(cache_key(req), resp.model_dump_json(), ex=self._ttl_s)


class SemanticCache:
    """Redis-backed semantic response cache partitioned by model, params, and context."""

    def __init__(
        self,
        redis: Redis,
        embedder: Embedder,
        *,
        threshold: float = 0.85,
        max_entries: int = 200,
        ttl_s: int = 3600,
        guard_enabled: bool = True,
        prefix: str = "cache:sem",
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("semantic cache threshold must be between 0.0 and 1.0")
        self._redis = redis
        self._embedder = embedder
        self.threshold = threshold
        self._max_entries = max_entries
        self._ttl_s = ttl_s
        self._guard_enabled = guard_enabled
        self._prefix = prefix

    async def lookup(
        self, req: ChatRequest, *, tenant_id: str | None = None
    ) -> tuple[CacheHit | None, list[float], dict[str, list[str]]]:
        """Return ``(hit_or_none, query_vector, query_signature)``."""
        prompt = extract_last_user_prompt(req)
        vector = await self._embedder.embed(prompt)
        query_sig = extract_signature(prompt)

        partition = semantic_partition_key(req, tenant_id=tenant_id)
        idx_key = f"{self._prefix}:idx:{partition}"
        raw_entries = await self._redis.lrange(idx_key, 0, self._max_entries - 1)

        candidates: list[tuple[float, str]] = []
        for raw in raw_entries:
            entry = json.loads(raw)
            if self._guard_enabled and not is_compatible(query_sig, entry.get("sig", {})):
                continue
            score = cosine_similarity(vector, entry["v"])
            if score >= self.threshold:
                candidates.append((score, entry["id"]))

        candidates.sort(key=lambda item: item[0], reverse=True)
        for score, entry_id in candidates:
            raw_resp = await self._redis.get(f"{self._prefix}:resp:{entry_id}")
            if raw_resp:
                return (
                    CacheHit(
                        response=ChatResponse.model_validate_json(raw_resp),
                        tier="semantic",
                        similarity=score,
                    ),
                    vector,
                    query_sig,
                )

        return None, vector, query_sig

    async def store(
        self,
        req: ChatRequest,
        vector: list[float],
        sig: dict[str, list[str]],
        resp: ChatResponse,
        *,
        tenant_id: str | None = None,
    ) -> None:
        entry_id = uuid.uuid4().hex
        partition = semantic_partition_key(req, tenant_id=tenant_id)
        idx_key = f"{self._prefix}:idx:{partition}"
        resp_key = f"{self._prefix}:resp:{entry_id}"
        index_record = json.dumps({"id": entry_id, "v": vector, "sig": sig}, separators=(",", ":"))
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.set(resp_key, resp.model_dump_json(), ex=self._ttl_s)
            pipe.lpush(idx_key, index_record)
            pipe.ltrim(idx_key, 0, self._max_entries - 1)
            pipe.expire(idx_key, self._ttl_s)
            await pipe.execute()
