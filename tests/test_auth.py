"""Unit and security tests for authentication, key hashing, expiry, and rate limits."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.auth.security import (
    AuthService,
    generate_api_key,
    hash_api_key,
    hash_password,
    verify_password,
)
from src.database.db import DatabaseManager


def test_password_hashing_and_verification() -> None:
    pw = "Cassiel_Admin_Secret_99"
    stored = hash_password(pw)
    assert pw not in stored
    assert verify_password(pw, stored) is True
    assert verify_password("wrong-password", stored) is False


def test_api_key_generation_and_validation(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "auth.db")
    auth = AuthService(db, default_rpm=2)

    issued = auth.create_api_key("harness-client", expires_in_days=5, request_limit=5, token_limit=1000)
    raw_key = issued["api_key"]
    meta = issued["metadata"]
    assert raw_key.startswith("sk-cassiel-")
    assert hash_api_key(raw_key) == db.get_api_key_by_hash(hash_api_key(raw_key))["key_hash"]

    # Missing / invalid / admin tokens rejected
    assert auth.validate_bearer_api_key(None)[1] == 401
    assert auth.validate_bearer_api_key("Basic abc")[1] == 401
    assert auth.validate_bearer_api_key("Bearer sk-cassiel-invalidtoken1234567890")[1] == 401

    adm_tok = auth.issue_admin_token()
    assert auth.verify_admin_token(adm_tok) is True
    assert auth.validate_bearer_api_key(f"Bearer {adm_tok}")[1] == 401

    # Valid key succeeds twice within RPM=2, then hits 429 on 3rd request
    rec1, code1, _ = auth.validate_bearer_api_key(f"Bearer {raw_key}")
    assert code1 == 200 and rec1 is not None
    rec2, code2, _ = auth.validate_bearer_api_key(f"Bearer {raw_key}")
    assert code2 == 200 and rec2 is not None
    rec3, code3, _ = auth.validate_bearer_api_key(f"Bearer {raw_key}")
    assert code3 == 429 and rec3 is None

    # Revoked key rejected with 401
    db.revoke_api_key(meta["id"])
    auth2 = AuthService(db, default_rpm=100)
    _, rev_code, _ = auth2.validate_bearer_api_key(f"Bearer {raw_key}")
    assert rev_code == 401


def test_expired_api_key_rejected(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "expired.db")
    auth = AuthService(db, default_rpm=100)
    plaintext, key_hash, key_prefix = generate_api_key()
    past = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    db.create_api_key("old-key", key_hash=key_hash, key_prefix=key_prefix, expires_at=past)

    rec, code, msg = auth.validate_bearer_api_key(f"Bearer {plaintext}")
    assert rec is None
    assert code == 401
    assert "expired" in msg.lower()


def test_admin_token_revocation_and_login_rate_limit(tmp_path: Path) -> None:
    import os
    from fastapi.testclient import TestClient
    from src.api.app import create_app
    from src.common.config import CassielConfig

    db = DatabaseManager(tmp_path / "brute.db")
    auth = AuthService(db, default_rpm=100)
    tok = auth.issue_admin_token()
    assert auth.verify_admin_token(tok) is True
    auth.revoke_admin_token(tok)
    assert auth.verify_admin_token(tok) is False

    os.environ["CASSIEL_ADMIN_PASSWORD"] = "BruteForceGuard!2026"
    app = create_app(config=CassielConfig(), db=db, use_mock_backend=True, auto_load_model=False)
    client = TestClient(app)

    for _ in range(12):
        r = client.post("/api/admin/auth/login", json={"password": "wrong-password"})
        assert r.status_code == 401

    locked = client.post("/api/admin/auth/login", json={"password": "BruteForceGuard!2026"})
    assert locked.status_code == 429
