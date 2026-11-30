# Authentication & Session Security

## Password Hashing
User passwords are hashed using Node `crypto.scrypt` with a 16-byte random hex salt (`N=16384`, `r=8`, `p=1`) and verified in constant time via `crypto.timingSafeEqual`. Plaintext passwords are never logged or returned by API responses.

## Session Cookies
Authenticated sessions issue an HMAC-SHA256 signed token stored in an `HttpOnly`, `SameSite=Lax`, `Secure` cookie (`hf_session`) with a 7-day TTL (`SESSION_TTL_SEC = 604800`).

## CSRF & Origin Protection
All state-changing endpoints (`POST`, `PATCH`, `DELETE`) verify the `Origin` header matches the `Host` header (`403 Forbidden` on mismatch) and enforce strict `Content-Security-Policy` (`frame-ancestors 'none'`).
