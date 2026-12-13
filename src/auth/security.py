"""Authentication, API key hashing, admin sessions, and rate limiting."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from typing import Any, Deque, Dict, Optional, Tuple

from src.database.db import DatabaseManager


API_KEY_PREFIX = "sk-cassiel-"


def hash_password(password: str, salt: Optional[bytes] = None) -> str:
    """Hash administrator password using scrypt with random 16-byte salt."""
    salt_bytes = salt if salt is not None else secrets.token_bytes(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt_bytes,
        n=2**14,
        r=8,
        p=1,
        dklen=32,
    )
    return "scrypt$16384$8$1$" + base64.b64encode(salt_bytes).decode("ascii") + "$" + base64.b64encode(derived).decode("ascii")


def verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time verification against a stored scrypt hash."""
    try:
        scheme, n_str, r_str, p_str, salt_b64, dk_b64 = stored_hash.split("$")
        if scheme != "scrypt":
            return False
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(dk_b64)
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=int(n_str),
            r=int(r_str),
            p=int(p_str),
            dklen=len(expected),
        )
        return hmac.compare_digest(derived, expected)
    except Exception:
        return False


def generate_api_key() -> Tuple[str, str, str]:
    """Return (plaintext_key, sha256_hex_hash, display_prefix)."""
    token = secrets.token_urlsafe(32)
    plaintext = f"{API_KEY_PREFIX}{token}"
    key_hash = hash_api_key(plaintext)
    key_prefix = plaintext[:18] + "..."
    return plaintext, key_hash, key_prefix


def hash_api_key(plaintext_key: str) -> str:
    """Compute deterministic SHA-256 hash of a bearer API key."""
    return hashlib.sha256(plaintext_key.encode("utf-8")).hexdigest()


class SlidingWindowRateLimiter:
    """Thread-safe per-key requests-per-minute rate limiter with stale-bucket pruning."""

    def __init__(self, window_seconds: int = 60) -> None:
        self.window_seconds = window_seconds
        self._events: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()
        self._ops = 0

    def check_and_record(self, bucket: str, max_requests: int) -> Tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            self._ops += 1
            if self._ops % 128 == 0:
                stale = [k for k, dq in self._events.items() if not dq or dq[-1] < cutoff]
                for k in stale:
                    del self._events[k]

            q = self._events[bucket]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= max_requests:
                retry_after = max(1, int(self.window_seconds - (now - q[0])))
                return False, retry_after
            q.append(now)
            return True, 0


class AuthService:
    """Handles API key lifecycle, bearer validation, and admin sessions."""

    def __init__(self, db: DatabaseManager, default_rpm: int = 60) -> None:
        self.db = db
        self.default_rpm = default_rpm
        self.rate_limiter = SlidingWindowRateLimiter(window_seconds=60)
        self.login_rate_limiter = SlidingWindowRateLimiter(window_seconds=60)
        self._revoked_admin_nonces: set[str] = set()
        self._nonce_lock = threading.Lock()
        self._session_secret = self._load_or_create_session_secret()

    def _load_or_create_session_secret(self) -> bytes:
        existing = self.db.get_setting("admin_session_secret")
        if isinstance(existing, str) and len(existing) >= 32:
            return base64.b64decode(existing.encode("ascii"))
        secret_bytes = secrets.token_bytes(32)
        self.db.set_setting(
            "admin_session_secret", base64.b64encode(secret_bytes).decode("ascii")
        )
        return secret_bytes

    def ensure_admin_initialized(self) -> Optional[str]:
        """
        Ensure an admin password hash exists without hardcoding credentials.
        Uses CASSIEL_ADMIN_PASSWORD if supplied; otherwise generates a strong random
        one-time password and returns it (only on first initialization).
        """
        if self.db.has_admin_password():
            return None
        env_pw = os.environ.get("CASSIEL_ADMIN_PASSWORD", "").strip()
        generated_pw: Optional[str] = None
        if len(env_pw) >= 10:
            raw_password = env_pw
        else:
            raw_password = secrets.token_urlsafe(18)
            generated_pw = raw_password
        self.db.set_admin_password_hash(hash_password(raw_password))
        return generated_pw

    def verify_admin_password(self, password: str) -> bool:
        stored = self.db.get_admin_password_hash()
        if not stored:
            return False
        return verify_password(password, stored)

    def update_admin_password(
        self, new_password: str, current_password: Optional[str] = None
    ) -> Tuple[bool, str]:
        if len(new_password) < 10:
            return False, "Password must be at least 10 characters."
        if self.db.has_admin_password():
            if not current_password or not self.verify_admin_password(current_password):
                return False, "Current administrator password is incorrect."
        self.db.set_admin_password_hash(hash_password(new_password))
        return True, "Administrator password updated."

    def issue_admin_token(self, ttl_seconds: int = 43200) -> str:
        payload = {
            "sub": "cassiel-admin",
            "exp": int(time.time()) + ttl_seconds,
            "nonce": secrets.token_hex(8),
        }
        raw = base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
        sig = hmac.new(self._session_secret, raw.encode("ascii"), hashlib.sha256).hexdigest()
        return f"adm_{raw}.{sig}"

    def verify_admin_token(self, token: str) -> bool:
        if not token.startswith("adm_") or "." not in token:
            return False
        try:
            body = token[4:]
            raw, sig = body.split(".", 1)
            expected = hmac.new(self._session_secret, raw.encode("ascii"), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(sig, expected):
                return False
            payload = json.loads(base64.urlsafe_b64decode(raw.encode("ascii")).decode("utf-8"))
            if payload.get("sub") != "cassiel-admin":
                return False
            if int(payload.get("exp", 0)) < int(time.time()):
                return False
            nonce = str(payload.get("nonce", ""))
            with self._nonce_lock:
                if nonce in self._revoked_admin_nonces:
                    return False
            return True
        except Exception:
            return False

    def revoke_admin_token(self, token: str) -> None:
        if not token.startswith("adm_") or "." not in token:
            return
        try:
            raw, _sig = token[4:].split(".", 1)
            payload = json.loads(base64.urlsafe_b64decode(raw.encode("ascii")).decode("utf-8"))
            nonce = str(payload.get("nonce", ""))
            if nonce:
                with self._nonce_lock:
                    self._revoked_admin_nonces.add(nonce)
        except Exception:
            pass

    def create_api_key(
        self,
        key_name: str,
        expires_in_days: Optional[int] = None,
        request_limit: Optional[int] = None,
        token_limit: Optional[int] = None,
    ) -> Dict[str, Any]:
        plaintext, key_hash, key_prefix = generate_api_key()
        expires_at = None
        if expires_in_days is not None:
            expires_at = (
                datetime.now(timezone.utc) + timedelta(days=expires_in_days)
            ).isoformat()
        record = self.db.create_api_key(
            key_name=key_name.strip(),
            key_hash=key_hash,
            key_prefix=key_prefix,
            expires_at=expires_at,
            request_limit=request_limit,
            token_limit=token_limit,
        )
        return {
            "api_key": plaintext,  # Shown once upon creation; never persisted in DB
            "metadata": record,
        }

    def validate_bearer_api_key(
        self, authorization_header: Optional[str]
    ) -> Tuple[Optional[Dict[str, Any]], int, str]:
        """
        Validate Authorization: Bearer sk-cassiel-... header.
        Returns (key_record, http_status, error_message).
        """
        if not authorization_header:
            return None, 401, "Missing Authorization header."
        parts = authorization_header.strip().split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return None, 401, "Invalid Authorization scheme. Expected Bearer token."
        token = parts[1].strip()
        if token.startswith("adm_"):
            return None, 401, "Administrator credentials cannot be used as API keys."
        if not token.startswith(API_KEY_PREFIX) or len(token) < 24:
            return None, 401, "Invalid API key format."

        key_hash = hash_api_key(token)
        record = self.db.get_api_key_by_hash(key_hash)
        if not record:
            return None, 401, "Invalid API key."
        if record["status"] == "revoked" or record["revoked_at"] is not None:
            return None, 401, "API key has been revoked."

        if record["expires_at"]:
            try:
                exp_dt = datetime.fromisoformat(record["expires_at"])
                if exp_dt.tzinfo is None:
                    exp_dt = exp_dt.replace(tzinfo=timezone.utc)
                if datetime.now(timezone.utc) >= exp_dt:
                    self.db.mark_key_expired(int(record["id"]))
                    return None, 401, "API key has expired."
            except Exception:
                return None, 401, "API key expiration metadata invalid."

        if record["status"] != "active":
            return None, 401, f"API key is {record['status']}."

        key_id = int(record["id"])
        totals = self.db.get_key_usage_totals(key_id)
        if record["request_limit"] is not None and totals["request_count"] >= int(record["request_limit"]):
            return None, 429, "API key total request quota exceeded."
        if record["token_limit"] is not None and totals["total_tokens"] >= int(record["token_limit"]):
            return None, 429, "API key token budget exceeded."

        rpm_setting = self.db.get_setting("default_rate_limit_rpm", self.default_rpm)
        rpm_limit = max(1, int(rpm_setting or self.default_rpm))
        allowed, retry_after = self.rate_limiter.check_and_record(f"key:{key_id}", rpm_limit)
        if not allowed:
            return None, 429, f"Rate limit exceeded. Retry after {retry_after}s."

        return record, 200, "ok"
