# Incident Response Playbook

## Database Deadlocks or Advisory Lock Contention
1. Inspect active locks in PostgreSQL via `pg_stat_activity` and check `pg_advisory_xact_lock` wait events.
2. Confirm `statement_timeout = 5000ms` is active so runaway queries terminate automatically without exhausting the pool.

## Sudden 429 Traffic Spike
1. Check `X-RateLimit-Remaining` and top client IPs in edge access logs.
2. If abusive traffic spans multiple serverless containers, promote rate-limit state from in-memory `Map` to shared Redis (`@upstash/ratelimit`).

## Rollback Verification
After reverting container digest or Vercel deployment, confirm `GET /api/health` returns `{"status":"ok","db":"up"}` and zero `5xx` entries appear in runtime logs for 10 minutes.
