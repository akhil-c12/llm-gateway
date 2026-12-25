from llm_gateway.providers import FakeProvider
from llm_gateway.schemas import ChatRequest


async def test_echoes_last_user_message_with_word_counts() -> None:
    req = ChatRequest.model_validate(
        {
            "model": "m",
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "second question"},
            ],
        }
    )
    resp = await FakeProvider().complete(req)
    assert resp.choices[0].message.content == "echo: second question"
    assert resp.usage.prompt_tokens == 6
    assert resp.usage.completion_tokens == 3
    assert resp.usage.total_tokens == 9


async def test_respects_max_tokens() -> None:
    req = ChatRequest.model_validate(
        {"model": "m", "messages": [{"role": "user", "content": "a b c d e"}], "max_tokens": 2}
    )
    resp = await FakeProvider().complete(req)
    assert resp.choices[0].message.content == "echo: a"
