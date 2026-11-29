# Deployment Runbook

## Pre-Flight Checks
1. Verify `DATABASE_URL` and `OLLAMA_HOST` environment variables are present.
2. Run database migrations before starting the API server.
3. Confirm `/health` returns `200 OK` within 2 seconds before routing traffic.

## Rollback
If p95 latency exceeds 500ms after deploy, switch the container tag back to the previous immutable SHA digest and re-run smoke tests.
