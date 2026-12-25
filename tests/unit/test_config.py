import pytest
from pydantic import ValidationError

from llm_gateway.config import Settings


def test_defaults_are_valid() -> None:
    s = Settings(_env_file=None)
    assert s.routes == {"fake-model": ["fake"]}


def test_providers_and_routes_parse_from_json_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "LLMGW_PROVIDERS",
        '[{"name":"openai","kind":"openai","base_url":"https://api.openai.com/v1",'
        '"api_key":"sk-test"},{"name":"fake","kind":"fake"}]',
    )
    monkeypatch.setenv("LLMGW_ROUTES", '{"gpt-4o-mini":["openai","fake"]}')
    s = Settings(_env_file=None)
    assert s.routes["gpt-4o-mini"] == ["openai", "fake"]
    key = s.providers[0].api_key
    assert key is not None
    assert key.get_secret_value() == "sk-test"
    assert "sk-test" not in repr(s)  # secrets never end up in logs via repr


def test_route_to_unknown_provider_is_rejected() -> None:
    with pytest.raises(ValidationError, match="unknown providers"):
        Settings(_env_file=None, routes={"m": ["nope"]})


def test_openai_provider_requires_base_url() -> None:
    with pytest.raises(ValidationError, match="requires base_url"):
        Settings(_env_file=None, providers=[{"name": "x", "kind": "openai"}], routes={"m": ["x"]})


def test_duplicate_provider_names_are_rejected() -> None:
    with pytest.raises(ValidationError, match="unique"):
        Settings(
            _env_file=None,
            providers=[{"name": "a", "kind": "fake"}, {"name": "a", "kind": "fake"}],
            routes={"m": ["a"]},
        )
