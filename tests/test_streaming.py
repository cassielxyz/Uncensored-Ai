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


def test_sse_include_usage_and_keepalive(tmp_path: Path, monkeypatch) -> None:
    import asyncio
    import src.api.app as app_mod

    os.environ["CASSIEL_ADMIN_PASSWORD"] = "KeepalivePass!2026"
    db = DatabaseManager(tmp_path / "keepalive.db")
    app = create_app(config=CassielConfig(), db=db, use_mock_backend=True, auto_load_model=False)
    client = TestClient(app)

    admin_tok = client.post("/api/admin/auth/login", json={"password": "KeepalivePass!2026"}).json()["admin_token"]
    api_key = client.post(
        "/api/admin/keys",
        headers={"X-Cassiel-Admin-Token": admin_tok},
        json={"key_name": "usage-key"},
    ).json()["api_key"]

    real_wait_for = asyncio.wait_for
    triggered = {"once": False}

    async def _one_timeout_wait_for(aw, timeout=None):
        if not triggered["once"]:
            triggered["once"] = True
            raise asyncio.TimeoutError()
        return await real_wait_for(aw, timeout=timeout)

    monkeypatch.setattr(app_mod.asyncio, "wait_for", _one_timeout_wait_for)

    with client.stream(
        "POST",
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "qwen3-8b-abliterated",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    ) as resp:
        assert resp.status_code == 200
        raw_lines = [ln for ln in resp.iter_lines() if ln]

    assert ": keepalive" in raw_lines
    data_lines = [ln for ln in raw_lines if ln.startswith("data: ")]
    assert data_lines[-1] == "data: [DONE]"
    finish_objs = [json.loads(ln[6:]) for ln in data_lines[:-1] if json.loads(ln[6:])["choices"][0].get("finish_reason")]
    assert len(finish_objs) == 1
    assert finish_objs[0]["usage"]["total_tokens"] > 0


def test_sse_client_disconnect_closes_generator_and_releases_semaphore(tmp_path: Path) -> None:
    import time
    from src.inference.backend import InferenceBackend, ModelStatus, StreamChunk, GenerationResult

    state = {"closed": False}

    class TrackableStreamBackend(InferenceBackend):
        def load(self) -> ModelStatus:
            return self.status()

        def status(self) -> ModelStatus:
            return ModelStatus(
                loaded=True,
                backend_name="trackable-mock",
                public_model_id="qwen3-8b-abliterated",
                resolved_repo_id="mock/trackable",
                requested_repo_id="mock/trackable",
            )

        def generate(self, messages, params):
            return GenerationResult(text="ok", prompt_tokens=2, completion_tokens=1, finish_reason="stop")

        def stream_generate(self, messages, params):
            try:
                yield StreamChunk(delta_text="first ", prompt_tokens=2, completion_tokens=1)
                time.sleep(0.05)
                yield StreamChunk(delta_text="second", prompt_tokens=2, completion_tokens=2, finish_reason="stop")
            finally:
                state["closed"] = True

        def shutdown(self) -> None:
            pass

    os.environ["CASSIEL_ADMIN_PASSWORD"] = "DisconnPass!2026"
    db = DatabaseManager(tmp_path / "disconn.db")
    app = create_app(config=CassielConfig(), db=db, backend=TrackableStreamBackend(), auto_load_model=False)
    client = TestClient(app)

    admin_tok = client.post("/api/admin/auth/login", json={"password": "DisconnPass!2026"}).json()["admin_token"]
    api_key = client.post(
        "/api/admin/keys",
        headers={"X-Cassiel-Admin-Token": admin_tok},
        json={"key_name": "disconn-key"},
    ).json()["api_key"]

    # Close stream immediately after receiving initial chunk
    with client.stream(
        "POST",
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "qwen3-8b-abliterated", "messages": [{"role": "user", "content": "hi"}], "stream": True},
    ) as resp:
        assert resp.status_code == 200
        it = resp.iter_lines()
        next(it)

    assert state["closed"] is True

    # Semaphore must have been released so subsequent non-stream generation succeeds
    follow = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "qwen3-8b-abliterated", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert follow.status_code == 200


def test_concurrent_streaming_requests_serialize(tmp_path: Path) -> None:
    import asyncio
    import time
    import threading
    import httpx
    from src.inference.backend import InferenceBackend, ModelStatus, StreamChunk, GenerationResult

    state_lock = threading.Lock()
    tracker = {"active": 0, "max_active": 0}

    class SerialCheckBackend(InferenceBackend):
        def load(self) -> ModelStatus:
            return self.status()

        def status(self) -> ModelStatus:
            return ModelStatus(
                loaded=True,
                backend_name="serial-mock",
                public_model_id="qwen3-8b-abliterated",
                resolved_repo_id="mock/serial",
                requested_repo_id="mock/serial",
            )

        def generate(self, messages, params):
            return GenerationResult(text="ok", prompt_tokens=2, completion_tokens=1, finish_reason="stop")

        def stream_generate(self, messages, params):
            with state_lock:
                tracker["active"] += 1
                tracker["max_active"] = max(tracker["max_active"], tracker["active"])
            try:
                yield StreamChunk(delta_text="alpha ", prompt_tokens=2, completion_tokens=1)
                time.sleep(0.05)
                yield StreamChunk(delta_text="omega", prompt_tokens=2, completion_tokens=2, finish_reason="stop")
            finally:
                with state_lock:
                    tracker["active"] -= 1

        def shutdown(self) -> None:
            pass

    os.environ["CASSIEL_ADMIN_PASSWORD"] = "ConcPass!2026"
    db = DatabaseManager(tmp_path / "conc.db")
    app = create_app(config=CassielConfig(), db=db, backend=SerialCheckBackend(), auto_load_model=False)

    async def _run() -> tuple[list[str], list[str]]:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as ac:
            login = await ac.post("/api/admin/auth/login", json={"password": "ConcPass!2026"})
            admin_tok = login.json()["admin_token"]
            key_r = await ac.post(
                "/api/admin/keys",
                headers={"X-Cassiel-Admin-Token": admin_tok},
                json={"key_name": "conc-key"},
            )
            api_key = key_r.json()["api_key"]

            async def _stream_once(prompt: str) -> list[str]:
                async with ac.stream(
                    "POST",
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={"model": "qwen3-8b-abliterated", "messages": [{"role": "user", "content": prompt}], "stream": True},
                ) as resp:
                    assert resp.status_code == 200
                    return [ln async for ln in resp.aiter_lines() if ln.startswith("data: ")]

            return await asyncio.gather(_stream_once("first"), _stream_once("second"))

    res1, res2 = asyncio.run(_run())
    assert res1[-1] == "data: [DONE]"
    assert res2[-1] == "data: [DONE]"
    assert tracker["max_active"] == 1
    assert tracker["active"] == 0
