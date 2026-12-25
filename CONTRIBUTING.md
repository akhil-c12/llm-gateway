# Contributing

```bash
make install          # uv sync + pre-commit hooks
make compose-up       # Postgres + Redis (+ gateway) in Docker
make lint typecheck   # ruff + mypy --strict
make test             # unit tests, no services needed
make test-integration # everything, against the compose Postgres/Redis
```

- Small, focused commits with [Conventional Commit](https://www.conventionalcommits.org/)
  messages (`feat:`, `fix:`, `test:`, `docs:`, `ci:`, `build:`, `refactor:`, `chore:`).
- New behaviour needs a test. Anything touching Redis or Postgres needs an
  integration test against the real service, not a mock.
- Schema changes: `uv run alembic revision --autogenerate -m "..."`, then
  review the generated file.
- Significant design choices get an ADR in `docs/adr/`.
