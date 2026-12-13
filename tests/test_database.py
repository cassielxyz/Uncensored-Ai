"""Unit tests for SQLite persistence, transactions, and secret safety."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.auth.security import generate_api_key, hash_password
from src.database.db import DatabaseManager


def test_sqlite_schema_and_transactions(tmp_path: Path) -> None:
    db_path = tmp_path / "test_cassiel.db"
    db = DatabaseManager(db_path)

    pw = "SuperStrongAdminPass!2026"
    db.set_admin_password_hash(hash_password(pw))
    assert db.has_admin_password() is True

    plaintext, key_hash, key_prefix = generate_api_key()
    rec = db.create_api_key(
        key_name="ci-key",
        key_hash=key_hash,
        key_prefix=key_prefix,
        request_limit=10,
        token_limit=5000,
    )
    assert rec["key_name"] == "ci-key"
    assert rec["status"] == "active"

    usage_id = db.record_usage(
        api_key_id=rec["id"],
        endpoint="/v1/chat/completions",
        model="qwen3-8b-abliterated",
        prompt_tokens=15,
        completion_tokens=25,
        response_time_ms=42.5,
        status_code=200,
    )
    assert usage_id > 0

    summary = db.get_analytics_summary()
    assert summary["total_requests"] == 1
    assert summary["total_tokens"] == 40
    assert summary["active_api_keys"] == 1

    # Verify zero plaintext secrets in SQLite dump
    conn = sqlite3.connect(db_path)
    dump = "\n".join(conn.iterdump())
    conn.close()
    assert plaintext not in dump
    assert pw not in dump

    # Revoke and delete
    assert db.revoke_api_key(rec["id"]) is True
    assert db.get_api_key_by_id(rec["id"])["status"] == "revoked"
    assert db.delete_api_key(rec["id"]) is True
    assert db.get_api_key_by_id(rec["id"]) is None


def test_expired_key_transition_and_quota_filtering(tmp_path: Path) -> None:
    from datetime import datetime, timedelta, timezone
    from src.auth.security import AuthService

    db = DatabaseManager(tmp_path / "quota_db.db")
    auth = AuthService(db, default_rpm=100)

    # Expired key transitions status from 'active' -> 'expired' upon validation
    plaintext, key_hash, key_prefix = generate_api_key()
    past = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
    exp_rec = db.create_api_key("expired-test", key_hash=key_hash, key_prefix=key_prefix, expires_at=past)
    assert exp_rec["status"] == "active"

    rec, code, _ = auth.validate_bearer_api_key(f"Bearer {plaintext}")
    assert rec is None and code == 401
    assert db.get_api_key_by_id(exp_rec["id"])["status"] == "expired"

    # Quota totals ignore /v1/models and >=400 rows
    active = auth.create_api_key("active-test")
    kid = int(active["metadata"]["id"])
    db.record_usage(kid, "/v1/models", "qwen3-8b-abliterated", 10, 0, 1.0, 200)
    db.record_usage(kid, "/v1/chat/completions", "qwen3-8b-abliterated", 100, 50, 2.0, 500)
    db.record_usage(kid, "/v1/chat/completions", "qwen3-8b-abliterated", 20, 30, 3.0, 200)

    totals = db.get_key_usage_totals(kid)
    assert totals["request_count"] == 1
    assert totals["total_tokens"] == 50
