# Observability & Alerting Runbook

## Service Level Objectives (SLOs)
- Availability target: 99.9% monthly uptime on `/api/health` and core redirect endpoints.
- Latency target: `p95 < 200ms` for URL shortener redirects and `p95 < 500ms` for authenticated dashboard queries.

## Error Budgets & Alerts
- Trigger a PagerDuty Sev-2 alert if HTTP `5xx` error rate exceeds `1%` over any 5-minute window.
- Trigger a database saturation alert when PostgreSQL connection pool wait time exceeds `250ms` or active connections exceed `80%` of `max=10`.

## Structured Logging
Emit JSON logs containing `requestId`, `route`, `statusCode`, and `durationMs`. Never log `authorization`, `cookie`, or `DATABASE_URL` values.
