from llm_gateway.cache import cache_key, is_cacheable
from llm_gateway.schemas import ChatRequest


def req(**kw: object) -> ChatRequest:
    base: dict[str, object] = {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0,
    }
    base.update(kw)
    return ChatRequest.model_validate(base)


def test_only_deterministic_requests_are_cacheable() -> None:
    assert is_cacheable(req(temperature=0))
    assert not is_cacheable(req(temperature=0.7))
    assert not is_cacheable(req(stream=True))


def test_key_is_independent_of_field_order_and_ignored_fields() -> None:
    a = ChatRequest.model_validate_json(
        '{"model":"m","temperature":0,"messages":[{"role":"user","content":"hi"}],"user":"x"}'
    )
    b = ChatRequest.model_validate_json(
        '{"messages":[{"content":"hi","role":"user"}],"model":"m","temperature":0}'
    )
    assert cache_key(a) == cache_key(b)


def test_key_changes_with_anything_that_affects_the_answer() -> None:
    base = cache_key(req())
    assert cache_key(req(model="other")) != base
    assert cache_key(req(max_tokens=5)) != base
    assert cache_key(req(top_p=0.5)) != base
    assert cache_key(req(messages=[{"role": "user", "content": "hello"}])) != base
    assert cache_key(req(messages=[{"role": "system", "content": "hi"}])) != base
