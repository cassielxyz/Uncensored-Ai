"""Unit tests for local model cache detection and zero-redownload resolution."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.backend import TransformersInferenceBackend


def test_local_hf_cache_hit_skips_network(tmp_path: Path) -> None:
    snap = (
        tmp_path
        / "hub"
        / "models--huihui-ai--Huihui-Qwen3-8B-abliterated-v2"
        / "snapshots"
        / "abc123"
    )
    snap.mkdir(parents=True)
    (snap / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
    (snap / "model-00001-of-00004.safetensors").write_bytes(b"stub")

    backend = TransformersInferenceBackend(
        requested_repo_id="huihui-ai/Qwen3-8B-abliterated",
        fallback_repos=["huihui-ai/Huihui-Qwen3-8B-abliterated-v2"],
        cache_dir=str(tmp_path),
    )
    repo, fallback_used, reason, local_only = backend._resolve_accessible_repo()
    assert repo == "huihui-ai/Huihui-Qwen3-8B-abliterated-v2"
    assert fallback_used is True
    assert local_only is True
    assert "pre-cached" in (reason or "").lower()


def test_explicit_local_model_dir_resolves_offline(tmp_path: Path) -> None:
    model_dir = tmp_path / "my_qwen3_dir"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")

    backend = TransformersInferenceBackend(requested_repo_id=str(model_dir))
    repo, fallback_used, _reason, local_only = backend._resolve_accessible_repo()
    assert repo == str(model_dir)
    assert fallback_used is False
    assert local_only is True
