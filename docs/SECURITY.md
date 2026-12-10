# Security Architecture & Controls

## Authentication Design

- **Administrator Access:** Protected by `scrypt` (`n=16384, r=8, p=1`) salted password hashing (`hashlib.scrypt` + `hmac.compare_digest`) and HMAC-SHA256 signed session tokens (`adm_...`) issued via `POST /api/admin/auth/login`.
- **No Hardcoded Credentials:** Initial admin passwords are supplied via `CASSIEL_ADMIN_PASSWORD` or generated randomly at runtime via `secrets.token_urlsafe`.
- **API Keys (`sk-cassiel-...`):** Generated using Python `secrets.token_urlsafe(32)`, displayed once at creation, and persisted exclusively as SHA-256 hashes (`key_hash`) in SQLite.

## Endpoint Isolation & Validation

- Normal `sk-cassiel-...` API keys cannot access administrator routes (`/api/admin/*`, `/v1/account/keys`).
- Administrator session tokens (`adm_...`) are explicitly rejected on `/v1/models` and `/v1/chat/completions`.
- Unauthenticated, invalid, expired, or revoked tokens receive **HTTP 401**.
- Sliding-window per-key RPM rate limits, total request limits, and token budgets return **HTTP 429**.
- Request bodies above `1 MiB` (`1,048,576` bytes) are rejected with **HTTP 413**.
- No shell-execution or arbitrary Python-execution HTTP endpoints exist.

## Credential & Data Safety

- `.gitignore` excludes `.env`, `.kaggle/`, `access_token`, `kaggle.json`, `*.db`, `*.sqlite`, logs, and model caches.
- Frontend assets contain zero embedded secrets and render markdown/code safely using DOM `textContent` (preventing XSS).
- Temporary notebook tunnels are disabled by default and gated by `evaluate_tunnel_policy()`.
