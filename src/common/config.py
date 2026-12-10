"""Shared configuration and constants for Cassiel Local AI."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


PRIMARY_MODEL_ID = "huihui-ai/Qwen3-8B-abliterated"
FALLBACK_MODEL_CANDIDATES = [
    "huihui-ai/Huihui-Qwen3-8B-abliterated-v2",
    "dphn/Dolphin3.0-Llama3.1-8B",
    "Qwen/Qwen2.5-Coder-7B-Instruct",
]

DEFAULT_PUBLIC_MODEL_ID = "qwen3-8b-abliterated"
DEFAULT_CONTEXT_LIMIT = 16384
MAX_CONTEXT_LIMIT = 40960
MAX_REQUEST_BODY_BYTES = 1_048_576  # 1 MiB


@dataclass(frozen=True)
class RuntimePaths:
    """Resolved filesystem paths for the current execution environment."""

    env_name: str  # "kaggle", "colab", or "local"
    base_dir: Path
    data_dir: Path
    cache_dir: Path
    db_path: Path


def resolve_runtime_paths(env_name: str, custom_base: str | None = None) -> RuntimePaths:
    """Resolve safe working, cache, and database paths per runtime."""
    if custom_base:
        base = Path(custom_base)
    elif env_name == "kaggle":
        base = Path("/kaggle/working/cassiel_local_ai")
    elif env_name == "colab":
        base = Path("/content/cassiel_local_ai")
    else:
        base = Path.cwd() / "cassiel_data"

    if env_name == "kaggle":
        # Keep large model weights in /tmp so /kaggle/working stays within its 20 GB cap.
        cache_dir = Path(os.environ.get("HF_HOME", "/tmp/cassiel_hf_cache"))
    elif env_name == "colab":
        cache_dir = Path(os.environ.get("HF_HOME", "/content/cassiel_hf_cache"))
    else:
        cache_dir = Path(os.environ.get("HF_HOME", str(base / "hf_cache")))

    data_dir = base / "data"
    db_path = data_dir / "cassiel.db"
    return RuntimePaths(
        env_name=env_name,
        base_dir=base,
        data_dir=data_dir,
        cache_dir=cache_dir,
        db_path=db_path,
    )


@dataclass
class CassielConfig:
    """Application configuration loaded from environment variables or defaults."""

    app_name: str = "Cassiel Local AI"
    app_version: str = "1.0.0"
    primary_model_repo: str = field(
        default_factory=lambda: os.environ.get("CASSIEL_MODEL_REPO", PRIMARY_MODEL_ID)
    )
    public_model_id: str = field(
        default_factory=lambda: os.environ.get("CASSIEL_PUBLIC_MODEL_ID", DEFAULT_PUBLIC_MODEL_ID)
    )
    fallback_repos: List[str] = field(default_factory=lambda: list(FALLBACK_MODEL_CANDIDATES))
    host: str = field(default_factory=lambda: os.environ.get("CASSIEL_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.environ.get("CASSIEL_PORT", "8000")))
    default_temperature: float = 0.6
    default_top_p: float = 0.95
    default_top_k: int = 20
    default_max_tokens: int = 1024
    default_repetition_penalty: float = 1.05
    context_limit: int = DEFAULT_CONTEXT_LIMIT
    enable_thinking_default: bool = False
    max_request_bytes: int = MAX_REQUEST_BODY_BYTES
    default_rate_limit_rpm: int = 60
    cors_origins: List[str] = field(
        default_factory=lambda: [
            origin.strip()
            for origin in os.environ.get(
                "CASSIEL_CORS_ORIGINS",
                "http://127.0.0.1:8000,http://localhost:8000",
            ).split(",")
            if origin.strip()
        ]
    )
