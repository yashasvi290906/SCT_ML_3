# Security Policy

## Supported Versions

Security fixes are backported to the latest release and, where practical, to the
previous minor release.

| Version | Supported          |
| ------- | ------------------ |
| 1.x     | :white_check_mark: |
| < 1.0   | :x:                |

## Reporting a Vulnerability

**Please do not open a public GitHub issue for security problems.**

Report suspected vulnerabilities privately to the maintainers by email at
`security@petinsight.dev` (placeholder — replace with a real address before
going live) or via a [GitHub Security Advisory](https://github.com/<owner>/<repo>/security/advisories/new).

What to include:

- Affected endpoint, component, or module (with file path if known)
- Steps to reproduce (config, request payload, environment)
- Impact assessment (what an attacker could achieve)
- Suggested fix, if you have one

### What happens next

1. **Acknowledgement** within 48 hours.
2. **Triage** and confirmation within 5 business days.
3. A fix is developed privately; you are credited (if you wish) when the
   advisory is published.
4. Details are disclosed after a patch is released (Coordinated Disclosure).

We are a small open-source project and appreciate your patience.

## Security design notes

This project follows a security-by-default posture:

- All user uploads are validated by magic bytes, MIME signature, file size, and
  zip-bomb limits before any decoding (`backend/app/core/security.py`).
- SSRF guard for outbound URL fetching (IP allow-list checks, no internal
  ranges, no link-local/multicast).
- JWT-based admin authentication with short-lived access tokens; production
  deployment **must** set `AUTH_REQUIRED=true`.
- Rate limiting per client IP (predict/upload/admin/auth tiers) — in-memory by
  default, with a Redis-ready pattern (`backend/app/core/redis_rate_limit.py`).
- Strict CSP, HSTS, X-Frame-Options, and Referrer-Policy headers served by the
  Next.js frontend (`frontend/next.config.ts`).
- Secrets never committed; all credentials come from environment variables
  (see `backend/.env.example`).
