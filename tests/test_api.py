"""Integration tests for OpenAI-compatible API, admin dashboard, and security limits."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.app import create_app
from src.common.config import CassielConfig
from src.database.db import DatabaseManager


def _make_test_client(tmp_path: Path) -> tuple[TestClient, TestClient, str, str]:
    os.environ["CASSIEL_ADMIN_PASSWORD"] = "TestAdminPassword!2026"
    cfg = CassielConfig(max_request_bytes=4096, default_rate_limit_rpm=50)
    db = DatabaseManager(tmp_path / "api_test.db")
    app = create_app(config=cfg, db=db, use_mock_backend=True, auto_load_model=False)
    admin_client = TestClient(app)
    anon_client = TestClient(app)

    login = admin_client.post("/api/admin/auth/login", json={"password": "TestAdminPassword!2026"})
    assert login.status_code == 200
    admin_token = login.json()["admin_token"]

    key_resp = admin_client.post(
        "/api/admin/keys",
        headers={"X-Cassiel-Admin-Token": admin_token},
        json={"key_name": "pytest-client", "token_limit": 10000},
    )
    assert key_resp.status_code == 201
    api_key = key_resp.json()["api_key"]
    return admin_client, anon_client, admin_token, api_key


def test_health_and_dashboard_assets(tmp_path: Path) -> None:
    _admin_client, anon_client, _admin_tok, _api_key = _make_test_client(tmp_path)
    assert anon_client.get("/health").status_code == 200
    assert anon_client.get("/v1/health").status_code == 200
    for asset in ["/", "/assets/tokens.css", "/assets/app.css", "/assets/app.js"]:
        r = anon_client.get(asset)
        assert r.status_code == 200


def test_openai_endpoints_and_auth_enforcement(tmp_path: Path) -> None:
    admin_client, anon_client, admin_tok, api_key = _make_test_client(tmp_path)

    # Unauthenticated protected endpoints return 401
    assert anon_client.get("/v1/models").status_code == 401
    assert anon_client.post("/v1/chat/completions", json={"model": "qwen3-8b-abliterated", "messages": [{"role": "user", "content": "hi"}]}).status_code == 401
    assert anon_client.get("/v1/account/usage").status_code == 401
    assert anon_client.get("/v1/account/keys").status_code == 401
    assert anon_client.get("/api/admin/overview").status_code == 401

    # Normal API key cannot access admin-only /v1/account/keys
    assert anon_client.get("/v1/account/keys", headers={"Authorization": f"Bearer {api_key}"}).status_code == 401
    # Admin token can access /v1/account/keys, but NOT /v1/models or /v1/chat/completions
    assert anon_client.get("/v1/account/keys", headers={"X-Cassiel-Admin-Token": admin_tok}).status_code == 200
    assert anon_client.get("/v1/models", headers={"Authorization": f"Bearer {admin_tok}"}).status_code == 401

    # Valid Bearer API key lists models and runs chat completions
    models_r = anon_client.get("/v1/models", headers={"Authorization": f"Bearer {api_key}"})
    assert models_r.status_code == 200
    assert models_r.json()["data"][0]["id"] == "qwen3-8b-abliterated"

    chat_r = anon_client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "qwen3-8b-abliterated",
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Write a python snippet"},
            ],
            "temperature": 0.4,
            "max_tokens": 128,
        },
    )
    assert chat_r.status_code == 200
    body = chat_r.json()
    assert body["object"] == "chat.completion"
    assert "python" in body["choices"][0]["message"]["content"].lower()
    assert body["usage"]["total_tokens"] > 0

    # DeepSeek Harness / PI_AI style payload: developer role + max_completion_tokens=128000
    dsh_r = anon_client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "qwen3-8b-abliterated",
            "messages": [
                {"role": "developer", "content": "You are concise."},
                {"role": "user", "content": "hiii"},
            ],
            "max_completion_tokens": 128000,
            "stream": False,
        },
    )
    assert dsh_r.status_code == 200

    # Account usage reflects request
    usage_r = anon_client.get("/v1/account/usage", headers={"Authorization": f"Bearer {api_key}"})
    assert usage_r.status_code == 200
    assert usage_r.json()["usage"]["total_requests"] >= 2

    # Admin analytics and settings work
    assert admin_client.get("/api/admin/analytics", headers={"X-Cassiel-Admin-Token": admin_tok}).status_code == 200
    upd = admin_client.put(
        "/api/admin/settings",
        headers={"X-Cassiel-Admin-Token": admin_tok},
        json={"default_temperature": 0.5},
    )
    assert upd.status_code == 200
    assert upd.json()["default_temperature"] == 0.5

    # Unknown model returns 404
    bad_model = anon_client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "nonexistent-model", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert bad_model.status_code == 404

    # Oversized request body returns 413
    huge_payload = {"model": "qwen3-8b-abliterated", "messages": [{"role": "user", "content": "A" * 6000}]}
    huge_r = anon_client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json=huge_payload,
    )
    assert huge_r.status_code == 413
