"""Streaming SSE tests for /v1/chat/completions and playground stream."""

from __future__ import annotations

import json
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


def test_sse_streaming_format_and_done_marker(tmp_path: Path) -> None:
    os.environ["CASSIEL_ADMIN_PASSWORD"] = "StreamAdminPass!2026"
    cfg = CassielConfig()
    db = DatabaseManager(tmp_path / "stream.db")
    app = create_app(config=cfg, db=db, use_mock_backend=True, auto_load_model=False)
    client = TestClient(app)

    login = client.post("/api/admin/auth/login", json={"password": "StreamAdminPass!2026"})
    admin_tok = login.json()["admin_token"]
    api_key = client.post(
        "/api/admin/keys",
        headers={"X-Cassiel-Admin-Token": admin_tok},
        json={"key_name": "stream-key"},
    ).json()["api_key"]

    with client.stream(
        "POST",
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "qwen3-8b-abliterated",
            "messages": [{"role": "user", "content": "Write python code"}],
            "stream": True,
        },
    ) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        lines = [ln for ln in resp.iter_lines() if ln.startswith("data: ")]

    assert len(lines) >= 3
    assert lines[-1] == "data: [DONE]"

    content_chunks = []
    finish_reasons = []
    for ln in lines[:-1]:
        obj = json.loads(ln[6:])
        assert obj["object"] == "chat.completion.chunk"
        choice = obj["choices"][0]
        if "content" in choice["delta"]:
            content_chunks.append(choice["delta"]["content"])
        if choice["finish_reason"] is not None:
            finish_reasons.append(choice["finish_reason"])

    assert len(content_chunks) > 1
    assert "stop" in finish_reasons

    # Playground stream works for authenticated admin
    with client.stream(
        "POST",
        "/api/admin/chat/stream",
        headers={"X-Cassiel-Admin-Token": admin_tok},
        json={
            "model": "qwen3-8b-abliterated",
            "messages": [{"role": "user", "content": "Hello Cassiel"}],
            "stream": True,
        },
    ) as pg_resp:
        assert pg_resp.status_code == 200
        pg_lines = [ln for ln in pg_resp.iter_lines() if ln.startswith("data: ")]
    assert pg_lines[-1] == "data: [DONE]"


def test_sse_stream_always_emits_finish_reason_on_empty_or_error(tmp_path: Path) -> None:
    from src.inference.backend import InferenceBackend, ModelStatus

    class BrokenStreamBackend(InferenceBackend):
        def load(self) -> ModelStatus:
            return self.status()

        def status(self) -> ModelStatus:
            return ModelStatus(
                loaded=True,
                backend_name="broken-mock",
                public_model_id="qwen3-8b-abliterated",
                resolved_repo_id="mock/broken",
                requested_repo_id="mock/broken",
            )

        def generate(self, messages, params):
            raise RuntimeError("boom")

        def stream_generate(self, messages, params):
            if False:
                yield
            raise RuntimeError("simulated worker crash")

        def shutdown(self) -> None:
            pass

    os.environ["CASSIEL_ADMIN_PASSWORD"] = "StreamErrPass!2026"
    db = DatabaseManager(tmp_path / "stream_err.db")
    app = create_app(config=CassielConfig(), db=db, backend=BrokenStreamBackend(), auto_load_model=False)
    client = TestClient(app)

    login = client.post("/api/admin/auth/login", json={"password": "StreamErrPass!2026"})
    admin_tok = login.json()["admin_token"]
    api_key = client.post(
        "/api/admin/keys",
        headers={"X-Cassiel-Admin-Token": admin_tok},
        json={"key_name": "err-key"},
    ).json()["api_key"]

    with client.stream(
        "POST",
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "qwen3-8b-abliterated",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    ) as resp:
        assert resp.status_code == 200
        lines = [ln for ln in resp.iter_lines() if ln.startswith("data: ")]

    assert lines[-1] == "data: [DONE]"
    payloads = [json.loads(ln[6:]) for ln in lines[:-1]]
    assert any(
        p.get("choices") and p["choices"][0].get("finish_reason") is not None
        for p in payloads
    )
