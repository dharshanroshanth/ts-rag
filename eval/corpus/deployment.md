# Deployment & Release Checklist

## Pre-Flight Environment Checks
1. Verify `AUTH_SECRET` (>= 16 chars) and `DATABASE_URL` exist as sensitive Vercel environment variables before triggering production deploys.
2. Confirm HTTP security headers include `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Strict-Transport-Security`.

## Smoke & Rollback Gate
Run `GET /api/health` after rollout and confirm `200 OK` within 2 seconds. If `5xx` errors spike above `1%`, immediately promote the previous immutable deployment in Vercel.
