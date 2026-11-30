# Architecture & Reliability Standards

## HTTP Client Retries & Timeouts
All outbound HTTP calls enforce `5s` connect timeout and `30s` request timeout. Transient `502`, `503`, and `504` responses retry with exponential backoff (`200ms`, `400ms`, `800ms`) plus jitter; never retry `400` or `401`.

## Idempotent Writes
Mutating link creation accepts an `Idempotency-Key` header guarded by `pg_advisory_xact_lock` and a SHA-256 request digest (`200` replay on identical body, `409 Conflict` on payload mismatch).

## Database Transactions & Migrations
Schema changes live in numbered `.sql` files inside `migrations/`, applied transactionally and recorded in `schema_migrations`. Remote PostgreSQL URLs normalize `sslmode=require` to `sslmode=verify-full`.
