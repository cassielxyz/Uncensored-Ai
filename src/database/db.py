"""SQLite persistence layer for API keys, usage logs, admin auth, and settings."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS api_keys (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    key_name TEXT NOT NULL,
    key_hash TEXT NOT NULL UNIQUE,
    key_prefix TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NULL,
    revoked_at TEXT NULL,
    last_used_at TEXT NULL,
    request_limit INTEGER NULL,
    token_limit INTEGER NULL,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'revoked', 'expired'))
);

CREATE INDEX IF NOT EXISTS idx_api_keys_hash ON api_keys(key_hash);
CREATE INDEX IF NOT EXISTS idx_api_keys_status ON api_keys(status);

CREATE TABLE IF NOT EXISTS api_usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    api_key_id INTEGER NULL,
    endpoint TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    response_time_ms REAL NOT NULL DEFAULT 0.0,
    status_code INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (api_key_id) REFERENCES api_keys(id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_api_usage_key_id ON api_usage(api_key_id);
CREATE INDEX IF NOT EXISTS idx_api_usage_created_at ON api_usage(created_at);

CREATE TABLE IF NOT EXISTS admin_settings (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_settings (
    setting_key TEXT PRIMARY KEY,
    setting_value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


class DatabaseManager:
    """Thread-safe parameterized SQLite repository."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._connect()
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _initialize(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(SCHEMA_SQL)
                conn.commit()
            finally:
                conn.close()

    # ------------------------------------------------------------------
    # Admin Settings
    # ------------------------------------------------------------------
    def has_admin_password(self) -> bool:
        with self.transaction() as conn:
            row = conn.execute("SELECT id FROM admin_settings WHERE id = 1").fetchone()
            return row is not None

    def get_admin_password_hash(self) -> Optional[str]:
        with self.transaction() as conn:
            row = conn.execute("SELECT password_hash FROM admin_settings WHERE id = 1").fetchone()
            return str(row["password_hash"]) if row else None

    def set_admin_password_hash(self, password_hash: str) -> None:
        now = utc_now_iso()
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO admin_settings (id, password_hash, created_at)
                VALUES (1, ?, ?)
                ON CONFLICT(id) DO UPDATE SET password_hash = excluded.password_hash
                """,
                (password_hash, now),
            )

    # ------------------------------------------------------------------
    # App Settings
    # ------------------------------------------------------------------
    def get_setting(self, key: str, default: Any = None) -> Any:
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT setting_value FROM app_settings WHERE setting_key = ?", (key,)
            ).fetchone()
            if not row:
                return default
            try:
                return json.loads(row["setting_value"])
            except Exception:
                return row["setting_value"]

    def get_all_settings(self) -> Dict[str, Any]:
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT setting_key, setting_value, updated_at FROM app_settings ORDER BY setting_key"
            ).fetchall()
            out: Dict[str, Any] = {}
            for row in rows:
                try:
                    out[row["setting_key"]] = json.loads(row["setting_value"])
                except Exception:
                    out[row["setting_key"]] = row["setting_value"]
            return out

    def set_setting(self, key: str, value: Any) -> None:
        now = utc_now_iso()
        serialized = json.dumps(value)
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO app_settings (setting_key, setting_value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(setting_key) DO UPDATE SET
                    setting_value = excluded.setting_value,
                    updated_at = excluded.updated_at
                """,
                (key, serialized, now),
            )

    # ------------------------------------------------------------------
    # API Keys (hashed only; plaintext never stored)
    # ------------------------------------------------------------------
    def create_api_key(
        self,
        key_name: str,
        key_hash: str,
        key_prefix: str,
        expires_at: Optional[str] = None,
        request_limit: Optional[int] = None,
        token_limit: Optional[int] = None,
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        with self.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT INTO api_keys (
                    key_name, key_hash, key_prefix, created_at, expires_at,
                    request_limit, token_limit, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'active')
                """,
                (key_name, key_hash, key_prefix, now, expires_at, request_limit, token_limit),
            )
            key_id = cursor.lastrowid
            row = conn.execute(
                """
                SELECT id, key_name, key_prefix, created_at, expires_at, revoked_at,
                       last_used_at, request_limit, token_limit, status
                FROM api_keys WHERE id = ?
                """,
                (key_id,),
            ).fetchone()
            return dict(row)  # type: ignore[arg-type]

    def get_api_key_by_hash(self, key_hash: str) -> Optional[Dict[str, Any]]:
        with self.transaction() as conn:
            row = conn.execute(
                """
                SELECT id, key_name, key_hash, key_prefix, created_at, expires_at,
                       revoked_at, last_used_at, request_limit, token_limit, status
                FROM api_keys WHERE key_hash = ?
                """,
                (key_hash,),
            ).fetchone()
            return dict(row) if row else None

    def get_api_key_by_id(self, key_id: int) -> Optional[Dict[str, Any]]:
        with self.transaction() as conn:
            row = conn.execute(
                """
                SELECT id, key_name, key_prefix, created_at, expires_at,
                       revoked_at, last_used_at, request_limit, token_limit, status
                FROM api_keys WHERE id = ?
                """,
                (key_id,),
            ).fetchone()
            return dict(row) if row else None

    def list_api_keys(self) -> List[Dict[str, Any]]:
        with self.transaction() as conn:
            rows = conn.execute(
                """
                SELECT
                    k.id, k.key_name, k.key_prefix, k.created_at, k.expires_at,
                    k.revoked_at, k.last_used_at, k.request_limit, k.token_limit, k.status,
                    COALESCE(COUNT(u.id), 0) AS total_requests,
                    COALESCE(SUM(u.total_tokens), 0) AS total_tokens
                FROM api_keys k
                LEFT JOIN api_usage u ON u.api_key_id = k.id
                GROUP BY k.id
                ORDER BY k.id DESC
                """
            ).fetchall()
            return [dict(row) for row in rows]

    def mark_key_expired(self, key_id: int) -> None:
        with self.transaction() as conn:
            conn.execute(
                "UPDATE api_keys SET status = 'expired' WHERE id = ? AND status = 'active'",
                (key_id,),
            )

    def revoke_api_key(self, key_id: int) -> bool:
        now = utc_now_iso()
        with self.transaction() as conn:
            cur = conn.execute(
                """
                UPDATE api_keys
                SET status = 'revoked', revoked_at = ?
                WHERE id = ? AND status != 'revoked'
                """,
                (now, key_id),
            )
            return cur.rowcount > 0

    def delete_api_key(self, key_id: int) -> bool:
        with self.transaction() as conn:
            cur = conn.execute("DELETE FROM api_keys WHERE id = ?", (key_id,))
            return cur.rowcount > 0

    def touch_api_key_last_used(self, key_id: int) -> None:
        now = utc_now_iso()
        with self.transaction() as conn:
            conn.execute("UPDATE api_keys SET last_used_at = ? WHERE id = ?", (now, key_id))

    def get_key_usage_totals(self, key_id: int) -> Dict[str, int]:
        with self.transaction() as conn:
            row = conn.execute(
                """
                SELECT
                    COALESCE(COUNT(*), 0) AS request_count,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens
                FROM api_usage
                WHERE api_key_id = ?
                """,
                (key_id,),
            ).fetchone()
            return {
                "request_count": int(row["request_count"]),
                "total_tokens": int(row["total_tokens"]),
            }

    # ------------------------------------------------------------------
    # Usage & Analytics
    # ------------------------------------------------------------------
    def record_usage(
        self,
        api_key_id: Optional[int],
        endpoint: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        response_time_ms: float,
        status_code: int,
    ) -> int:
        now = utc_now_iso()
        total_tokens = max(0, int(prompt_tokens)) + max(0, int(completion_tokens))
        with self.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO api_usage (
                    api_key_id, endpoint, model, prompt_tokens, completion_tokens,
                    total_tokens, response_time_ms, status_code, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    api_key_id,
                    endpoint,
                    model,
                    int(prompt_tokens),
                    int(completion_tokens),
                    total_tokens,
                    float(response_time_ms),
                    int(status_code),
                    now,
                ),
            )
            if api_key_id is not None:
                conn.execute(
                    "UPDATE api_keys SET last_used_at = ? WHERE id = ?",
                    (now, api_key_id),
                )
            return int(cur.lastrowid)

    def get_analytics_summary(self, limit: int = 50) -> Dict[str, Any]:
        with self.transaction() as conn:
            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_requests,
                    SUM(CASE WHEN status_code >= 200 AND status_code < 400 THEN 1 ELSE 0 END) AS successful_requests,
                    SUM(CASE WHEN status_code >= 400 THEN 1 ELSE 0 END) AS failed_requests,
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(AVG(response_time_ms), 0.0) AS avg_response_time_ms
                FROM api_usage
                """
            ).fetchone()

            active_keys = conn.execute(
                "SELECT COUNT(*) AS cnt FROM api_keys WHERE status = 'active'"
            ).fetchone()

            per_key_rows = conn.execute(
                """
                SELECT
                    k.id, k.key_name, k.key_prefix, k.status,
                    COUNT(u.id) AS requests,
                    COALESCE(SUM(u.total_tokens), 0) AS tokens,
                    COALESCE(AVG(u.response_time_ms), 0.0) AS avg_latency_ms,
                    SUM(CASE WHEN u.status_code >= 400 THEN 1 ELSE 0 END) AS errors
                FROM api_keys k
                LEFT JOIN api_usage u ON u.api_key_id = k.id
                GROUP BY k.id
                ORDER BY requests DESC, k.id DESC
                """
            ).fetchall()

            recent_rows = conn.execute(
                """
                SELECT
                    u.id, u.api_key_id, k.key_name, k.key_prefix, u.endpoint, u.model,
                    u.prompt_tokens, u.completion_tokens, u.total_tokens,
                    u.response_time_ms, u.status_code, u.created_at
                FROM api_usage u
                LEFT JOIN api_keys k ON k.id = u.api_key_id
                ORDER BY u.id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

            total_req = int(agg["total_requests"] or 0)
            failed_req = int(agg["failed_requests"] or 0)
            return {
                "total_requests": total_req,
                "successful_requests": int(agg["successful_requests"] or 0),
                "failed_requests": failed_req,
                "error_rate_pct": round((failed_req / total_req) * 100.0, 2) if total_req else 0.0,
                "prompt_tokens": int(agg["prompt_tokens"] or 0),
                "completion_tokens": int(agg["completion_tokens"] or 0),
                "total_tokens": int(agg["total_tokens"] or 0),
                "avg_response_time_ms": round(float(agg["avg_response_time_ms"] or 0.0), 2),
                "active_api_keys": int(active_keys["cnt"] or 0),
                "per_key_usage": [dict(r) for r in per_key_rows],
                "recent_requests": [dict(r) for r in recent_rows],
            }

    def get_usage_for_key(self, key_id: int, limit: int = 50) -> Dict[str, Any]:
        with self.transaction() as conn:
            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_requests,
                    SUM(CASE WHEN status_code >= 200 AND status_code < 400 THEN 1 ELSE 0 END) AS successful_requests,
                    SUM(CASE WHEN status_code >= 400 THEN 1 ELSE 0 END) AS failed_requests,
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(AVG(response_time_ms), 0.0) AS avg_response_time_ms
                FROM api_usage
                WHERE api_key_id = ?
                """,
                (key_id,),
            ).fetchone()
            recent = conn.execute(
                """
                SELECT id, endpoint, model, prompt_tokens, completion_tokens,
                       total_tokens, response_time_ms, status_code, created_at
                FROM api_usage
                WHERE api_key_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (key_id, limit),
            ).fetchall()
            return {
                "total_requests": int(agg["total_requests"] or 0),
                "successful_requests": int(agg["successful_requests"] or 0),
                "failed_requests": int(agg["failed_requests"] or 0),
                "prompt_tokens": int(agg["prompt_tokens"] or 0),
                "completion_tokens": int(agg["completion_tokens"] or 0),
                "total_tokens": int(agg["total_tokens"] or 0),
                "avg_response_time_ms": round(float(agg["avg_response_time_ms"] or 0.0), 2),
                "recent_requests": [dict(r) for r in recent],
            }
