from __future__ import annotations

import httpx
import pytest
import respx

from llm_gateway.cache import (
    extract_signature,
    is_compatible,
    is_semantically_cacheable,
    semantic_partition_key,
)
from llm_gateway.config import Settings
from llm_gateway.embeddings import (
    EmbedderError,
    LocalHashEmbedder,
    OpenAICompatEmbedder,
    cosine_similarity,
)
from llm_gateway.schemas import ChatRequest


def make_req(content: str, **kw: object) -> ChatRequest:
    base: dict[str, object] = {
        "model": "fake-model",
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
    }
    base.update(kw)
    return ChatRequest.model_validate(base)


async def test_local_hash_embedder_similarity_and_empty() -> None:
    emb = LocalHashEmbedder()
    v1 = await emb.embed("How do I reset my password?")
    v2 = await emb.embed("how do i reset my password")
    v3 = await emb.embed("Explain Kubernetes readiness probes")
    v_empty = await emb.embed("!!!")

    assert len(v1) == 512
    assert cosine_similarity(v1, v2) == pytest.approx(1.0, abs=1e-6)
    assert cosine_similarity(v1, v3) < 0.4
    assert all(x == 0.0 for x in v_empty)
    assert cosine_similarity(v1, v_empty) == 0.0
    assert cosine_similarity([1.0], [1.0, 2.0]) == 0.0


@respx.mock
async def test_openai_compat_embedder_success_and_errors() -> None:
    base = "https://embed.test/v1"
    emb = OpenAICompatEmbedder(base, "text-embedding-3-small", api_key="sk-emb", timeout_s=2.0)
    try:
        route = respx.post(f"{base}/embeddings").respond(
            200, json={"data": [{"embedding": [0.6, 0.8]}]}
        )
        vec = await emb.embed("hello")
        assert vec == [0.6, 0.8]
        assert route.calls.last.request.headers["authorization"] == "Bearer sk-emb"

        respx.post(f"{base}/embeddings").mock(side_effect=httpx.ReadTimeout("slow"))
        with pytest.raises(EmbedderError, match="timed out"):
            await emb.embed("hello")

        respx.post(f"{base}/embeddings").mock(side_effect=httpx.ConnectError("down"))
        with pytest.raises(EmbedderError, match="ConnectError"):
            await emb.embed("hello")

        respx.post(f"{base}/embeddings").respond(500, json={"error": "boom"})
        with pytest.raises(EmbedderError, match="500"):
            await emb.embed("hello")

        respx.post(f"{base}/embeddings").respond(200, json={"data": []})
        with pytest.raises(EmbedderError, match="invalid embedding"):
            await emb.embed("hello")
    finally:
        await emb.aclose()


def test_semantic_partition_isolates_params_system_and_history() -> None:
    base = semantic_partition_key(make_req("Explain why"))
    diff_model = semantic_partition_key(make_req("Explain why", model="other"))
    diff_temp = semantic_partition_key(make_req("Explain why", temperature=0.5))
    diff_max = semantic_partition_key(make_req("Explain why", max_tokens=50))
    diff_sys = semantic_partition_key(
        ChatRequest.model_validate(
            {
                "model": "fake-model",
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": "Answer in French"},
                    {"role": "user", "content": "Explain why"},
                ],
            }
        )
    )
    diff_turn = semantic_partition_key(
        ChatRequest.model_validate(
            {
                "model": "fake-model",
                "temperature": 0,
                "messages": [
                    {"role": "user", "content": "Topic A"},
                    {"role": "assistant", "content": "Ok"},
                    {"role": "user", "content": "Explain why"},
                ],
            }
        )
    )
    diff_tenant = semantic_partition_key(make_req("Explain why"), tenant_id="key:2")
    trailing_tool_a = ChatRequest.model_validate(
        {
            "model": "fake-model",
            "temperature": 0,
            "messages": [
                {"role": "user", "content": "Explain why"},
                {"role": "tool", "content": "result=1"},
            ],
        }
    )
    trailing_tool_b = ChatRequest.model_validate(
        {
            "model": "fake-model",
            "temperature": 0,
            "messages": [
                {"role": "user", "content": "Explain why"},
                {"role": "tool", "content": "result=2"},
            ],
        }
    )
    assert is_semantically_cacheable(make_req("Explain why"))
    assert not is_semantically_cacheable(trailing_tool_a)
    assert (
        len(
            {
                base,
                diff_model,
                diff_temp,
                diff_max,
                diff_sys,
                diff_turn,
                diff_tenant,
                semantic_partition_key(trailing_tool_a),
                semantic_partition_key(trailing_tool_b),
            }
        )
        == 9
    )


@pytest.mark.parametrize(
    ("cached_prompt", "incoming_prompt", "expected_compatible"),
    [
        # Genuine paraphrases -> compatible
        ("What is the capital of France?", "Which city is the capital of France?", True),
        ("How do I reset my password?", "how do i reset my password", True),
        ("Write quicksort in Python", "Show me quicksort code in Python", True),
        # Hard negatives -> MUST be rejected even if cosine similarity is high
        ("What is the capital of France?", "What is the capital of Germany?", False),
        ("What is the capital of France?", "what is the capital of germany?", False),
        ("Status of order 1042", "Status of order 1043", False),
        ("How do I enable dark mode?", "How do I disable dark mode?", False),
        ("Delete the user record", "Do not delete the user record", False),
        ("Explain Kubernetes liveness probe", "Explain Kubernetes readiness probe", False),
        ("Write quicksort in Python", "Write quicksort in Rust", False),
        ("How do I undo the last git commit?", "How do I squash several git commits?", False),
        ("Explain Python 3.12 features", "Explain Python 3.13 features", False),
        ("Call get_user endpoint", "Call delete_user endpoint", False),
        ("Create a user account", "Delete a user account", False),
        ("Send a PUT request", "Send a DELETE request", False),
        ("Redis caching guide", "Memcached caching guide", False),
        ("France population size", "Germany population size", False),
    ],
)
def test_hard_negative_compatibility_guard(
    cached_prompt: str, incoming_prompt: str, expected_compatible: bool
) -> None:
    sig_a = extract_signature(cached_prompt)
    sig_b = extract_signature(incoming_prompt)
    assert is_compatible(sig_b, sig_a) is expected_compatible


def test_openai_embedder_requires_base_url() -> None:
    with pytest.raises(ValueError, match="semantic_embedder_base_url"):
        Settings(
            _env_file=None,
            semantic_cache_enabled=True,
            semantic_embedder_kind="openai",
        )
