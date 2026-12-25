import pytest

from llm_gateway.circuit import CircuitBreaker, State
from llm_gateway.metrics import Metrics
from llm_gateway.providers import FakeProvider, ProviderError
from llm_gateway.router import AllProvidersFailedError, Router, UnknownModelError
from llm_gateway.schemas import ChatRequest, ChatResponse


class FailingProvider:
    def __init__(self, name: str, *, retryable: bool = True) -> None:
        self.name = name
        self.calls = 0
        self.retryable = retryable

    async def complete(self, req: ChatRequest) -> ChatResponse:
        self.calls += 1
        raise ProviderError(f"{self.name} down", retryable=self.retryable, status_code=503)

    async def aclose(self) -> None:
        return None


REQ = ChatRequest.model_validate({"model": "m", "messages": [{"role": "user", "content": "hi"}]})


def build(
    chain: list[str], providers: dict[str, object], threshold: int = 2
) -> tuple[Router, dict[str, CircuitBreaker]]:
    breakers = {n: CircuitBreaker(threshold, 60) for n in providers}
    return Router(providers, {"m": chain}, breakers, Metrics()), breakers  # type: ignore[arg-type]


async def test_primary_success_does_not_touch_fallback() -> None:
    backup = FailingProvider("backup")
    router, _ = build(["primary", "backup"], {"primary": FakeProvider("primary"), "backup": backup})
    result = await router.complete(REQ)
    assert result.provider == "primary"
    assert backup.calls == 0


async def test_falls_back_on_retryable_error() -> None:
    primary = FailingProvider("primary")
    router, _ = build(["primary", "backup"], {"primary": primary, "backup": FakeProvider("backup")})
    result = await router.complete(REQ)
    assert result.provider == "backup"
    assert result.response.choices[0].message.content == "echo: hi"
    assert primary.calls == 1


async def test_non_retryable_error_is_raised_without_fallback() -> None:
    primary = FailingProvider("primary", retryable=False)
    backup = FailingProvider("backup")
    router, breakers = build(["primary", "backup"], {"primary": primary, "backup": backup})
    with pytest.raises(ProviderError):
        await router.complete(REQ)
    assert backup.calls == 0
    assert breakers["primary"].state is State.CLOSED  # a bad request isn't a sick provider


async def test_open_circuit_skips_provider_entirely() -> None:
    primary = FailingProvider("primary")
    router, breakers = build(
        ["primary", "backup"], {"primary": primary, "backup": FakeProvider("backup")}, threshold=2
    )
    await router.complete(REQ)
    await router.complete(REQ)
    assert breakers["primary"].state is State.OPEN
    await router.complete(REQ)
    assert primary.calls == 2  # third request never reached the broken provider


async def test_all_failing_lists_every_attempt() -> None:
    router, _ = build(["a", "b"], {"a": FailingProvider("a"), "b": FailingProvider("b")})
    with pytest.raises(AllProvidersFailedError) as info:
        await router.complete(REQ)
    assert info.value.attempts == ["a down", "b down"]


async def test_unknown_model() -> None:
    router, _ = build(["a"], {"a": FakeProvider("a")})
    with pytest.raises(UnknownModelError):
        await router.complete(REQ.model_copy(update={"model": "nope"}))
