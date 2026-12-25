# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
the project uses [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-26

### Added
- OpenAI-compatible `POST /v1/chat/completions` (non-streaming), `GET /v1/models`,
  `GET /v1/usage`.
- API keys stored as SHA-256 hashes, with per-key rate limit overrides.
- Redis token-bucket rate limiting (atomic Lua, Redis clock), with configurable
  fail-open/fail-closed behavior.
- Two-tier Redis response cache for `temperature == 0` requests: exact
  canonical-hash lookup followed by tenant-partitioned semantic similarity
  search with a structural hard-negative compatibility guard.
- Pluggable embedding providers (`LocalHashEmbedder` and `OpenAICompatEmbedder`).
- Static and complexity-aware (`cheap` vs `strong`) provider routing with
  cross-tier fallback and cancellation-safe per-provider circuit breakers.
- Postgres usage accounting with Alembic migrations.
- `/healthz`, `/readyz`, Prometheus `/metrics`, JSON logs with request IDs,
  graceful shutdown.
- Multi-stage non-root Docker image, docker-compose stack, Helm chart (migration
  hook, probes, HPA, PDB, optional Ingress), Makefile, load test scripts,
  CI, and container image release workflow.
