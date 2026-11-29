# Local Architecture Overview

## Retry & Backoff Policy
All outbound HTTP clients use bounded timeouts (`5s` connect, `30s` request) and exponential backoff with jitter (`200ms`, `400ms`, `800ms`) for transient `502`/`503`/`504` errors. Never retry `400` or `401` client errors.

## Idempotency
Write endpoints require an `Idempotency-Key` header (UUIDv4) persisted alongside the database transaction in `idempotency_keys` so network retries never create duplicate records.
