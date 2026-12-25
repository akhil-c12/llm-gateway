"""Integration fixtures: real Redis and Postgres, schema created by Alembic.

Set TEST_REDIS_URL and TEST_DATABASE_URL (``make test-integration`` and CI do).
Without them these tests are skipped, so ``pytest`` works on a bare laptop.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

REDIS_URL = os.environ.get("TEST_REDIS_URL")
DATABASE_URL = os.environ.get("TEST_DATABASE_URL")
ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.integration


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if "integration" in item.nodeid:
            item.add_marker(pytest.mark.integration)
            if not (REDIS_URL and DATABASE_URL):
                item.add_marker(pytest.mark.skip(reason="TEST_REDIS_URL/TEST_DATABASE_URL not set"))


@pytest.fixture(scope="session")
def migrated_db() -> str:
    assert DATABASE_URL
    os.environ["LLMGW_DATABASE_URL"] = DATABASE_URL
    from llm_gateway.config import get_settings

    get_settings.cache_clear()
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "migrations"))
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")
    return DATABASE_URL


@pytest.fixture
async def clean_db(migrated_db: str) -> str:
    engine = create_async_engine(migrated_db)
    async with engine.begin() as conn:
        await conn.execute(text("TRUNCATE usage_records, api_keys RESTART IDENTITY CASCADE"))
    await engine.dispose()
    return migrated_db


@pytest.fixture
async def redis() -> AsyncIterator[Redis]:
    assert REDIS_URL
    from llm_gateway.services import make_redis

    client = make_redis(REDIS_URL)  # same pool settings as the app
    await client.flushdb()
    yield client
    await client.flushdb()
    await client.aclose()
