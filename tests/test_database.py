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
