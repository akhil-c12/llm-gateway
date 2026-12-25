"""Admin CLI: ``llm-gateway serve | create-key``. Migrations run via ``alembic upgrade head``."""

from __future__ import annotations

import argparse
import asyncio

from llm_gateway.config import get_settings
from llm_gateway.db import Database


async def _create_key(name: str, rpm: int | None, burst: int | None) -> None:
    db = Database(get_settings().database_url)
    try:
        key, plaintext = await db.create_key(name, rpm, burst)
    finally:
        await db.close()
    print(f"created key {key.name!r} (id={key.id})")
    print(f"api key (shown once): {plaintext}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="llm-gateway")
    sub = parser.add_subparsers(dest="cmd", required=True)

    serve = sub.add_parser("serve", help="run the HTTP server")
    serve.add_argument("--host", default="0.0.0.0")  # noqa: S104 - container default
    serve.add_argument("--port", type=int, default=8080)

    ck = sub.add_parser("create-key", help="create an API key")
    ck.add_argument("name")
    ck.add_argument("--rpm", type=int, default=None, help="requests per minute")
    ck.add_argument("--burst", type=int, default=None, help="bucket size")

    args = parser.parse_args(argv)
    if args.cmd == "serve":
        import uvicorn

        uvicorn.run(
            "llm_gateway.app:create_app",
            factory=True,
            host=args.host,
            port=args.port,
            proxy_headers=True,
            timeout_graceful_shutdown=20,
            log_config=None,
        )
    else:
        asyncio.run(_create_key(args.name, args.rpm, args.burst))


if __name__ == "__main__":
    main()
