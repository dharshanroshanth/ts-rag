/** Sliding/fixed window rate limiter and SSRF target guard. */

export const AUTH_RATE_LIMIT_MAX = 10; // 10 attempts per 60s window
export const WRITE_RATE_LIMIT_MAX = 60; // 60 writes per 60s window

export function isPrivateOrLoopbackHost(hostname: string): boolean {
  const host = hostname.toLowerCase();
  return (
    host === 'localhost' ||
    host === '127.0.0.1' ||
    host === '::1' ||
    host.startsWith('10.') ||
    host.startsWith('192.168.') ||
    host === '169.254.169.254'
  );
}

export function buildRateLimitHeaders(remaining: number, retryAfterSec: number): Record<string, string> {
  return {
    'X-RateLimit-Remaining': String(remaining),
    'Retry-After': String(retryAfterSec),
  };
}
