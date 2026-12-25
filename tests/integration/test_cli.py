import pytest

from llm_gateway.cli import main
from llm_gateway.db import Database


async def test_create_key_prints_key_once_and_stores_only_hash(
    clean_db: str, capsys: pytest.CaptureFixture[str]
) -> None:
    import asyncio

    await asyncio.to_thread(main, ["create-key", "ci-user", "--rpm", "30", "--burst", "5"])
    out = capsys.readouterr().out
    plaintext = out.strip().splitlines()[-1].split(": ", 1)[1]
    assert plaintext.startswith("gw-")

    db = Database(clean_db)
    try:
        key = await db.find_active_key(plaintext)
        assert key is not None
        assert (key.name, key.rate_limit_rpm, key.burst) == ("ci-user", 30, 5)
        assert plaintext not in key.key_hash
    finally:
        await db.close()
