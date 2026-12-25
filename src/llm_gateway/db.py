"""Postgres persistence: API keys and per-request usage records."""

from __future__ import annotations

import hashlib
import secrets
from datetime import UTC, datetime

from sqlalchemy import BigInteger, Boolean, DateTime, ForeignKey, Integer, String, func, select
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

KEY_PREFIX = "gw-"


class Base(DeclarativeBase):
    pass


class ApiKey(Base):
    __tablename__ = "api_keys"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    # Only a SHA-256 of the key is stored; the plaintext is shown once at creation.
    key_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    rate_limit_rpm: Mapped[int | None] = mapped_column(Integer)
    burst: Mapped[int | None] = mapped_column(Integer)
    active: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class UsageRecord(Base):
    __tablename__ = "usage_records"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    api_key_id: Mapped[int] = mapped_column(ForeignKey("api_keys.id"), index=True)
    model: Mapped[str] = mapped_column(String(200))
    provider: Mapped[str | None] = mapped_column(String(100))
    status_code: Mapped[int] = mapped_column(Integer)
    cached: Mapped[bool] = mapped_column(Boolean, default=False)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    latency_ms: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), index=True
    )


def hash_key(plaintext: str) -> str:
    return hashlib.sha256(plaintext.encode()).hexdigest()


def generate_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(32)


class Database:
    def __init__(self, url: str) -> None:
        self.engine: AsyncEngine = create_async_engine(url, pool_pre_ping=True, pool_size=10)
        self.sessions = async_sessionmaker(self.engine, expire_on_commit=False)

    async def ping(self) -> None:
        async with self.engine.connect() as conn:
            await conn.execute(select(1))

    async def close(self) -> None:
        await self.engine.dispose()

    async def create_key(
        self, name: str, rate_limit_rpm: int | None = None, burst: int | None = None
    ) -> tuple[ApiKey, str]:
        plaintext = generate_key()
        key = ApiKey(
            name=name, key_hash=hash_key(plaintext), rate_limit_rpm=rate_limit_rpm, burst=burst
        )
        async with self.sessions() as s, s.begin():
            s.add(key)
        return key, plaintext

    async def find_active_key(self, plaintext: str) -> ApiKey | None:
        async with self.sessions() as s:
            result = await s.execute(
                select(ApiKey).where(ApiKey.key_hash == hash_key(plaintext), ApiKey.active)
            )
            return result.scalar_one_or_none()

    async def record_usage(self, record: UsageRecord) -> None:
        async with self.sessions() as s, s.begin():
            s.add(record)

    async def usage_summary(self, key: ApiKey) -> dict[str, int]:
        async with self.sessions() as s:
            row = (
                await s.execute(
                    select(
                        func.count(UsageRecord.id),
                        func.count(UsageRecord.id).filter(UsageRecord.cached),
                        func.coalesce(func.sum(UsageRecord.prompt_tokens), 0),
                        func.coalesce(func.sum(UsageRecord.completion_tokens), 0),
                    ).where(UsageRecord.api_key_id == key.id)
                )
            ).one()
        requests, cached, prompt, completion = (int(v) for v in row)
        return {
            "requests": requests,
            "cached_requests": cached,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        }
