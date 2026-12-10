"""Tests for inline notebook panel rendering and batch detection."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.auth.security import AuthService
from src.database.db import DatabaseManager
from src.runtime.environment import evaluate_tunnel_policy
from src.runtime.notebook_panel import is_batch_execution, render_static_summary_html


def test_batch_detection_and_static_panel_html(tmp_path: Path) -> None:
    os.environ["KAGGLE_KERNEL_RUN_TYPE"] = "Batch"
    assert is_batch_execution() is True
    assert evaluate_tunnel_policy("kaggle")[0] is False

    os.environ["KAGGLE_KERNEL_RUN_TYPE"] = "Interactive"
    assert is_batch_execution() is False
    assert evaluate_tunnel_policy("kaggle")[0] is True
    os.environ.pop("KAGGLE_KERNEL_RUN_TYPE", None)

    os.environ.pop("CASSIEL_COLAB_PAID_AUTHORIZED", None)
    assert evaluate_tunnel_policy("colab")[0] is False
    os.environ["CASSIEL_COLAB_PAID_AUTHORIZED"] = "1"
    assert evaluate_tunnel_policy("colab")[0] is True
    os.environ.pop("CASSIEL_COLAB_PAID_AUTHORIZED", None)

    db = DatabaseManager(tmp_path / "panel.db")
    auth = AuthService(db)
    issued = auth.create_api_key("panel-test-key")

    html_out = render_static_summary_html(
        base_url="http://127.0.0.1:8000",
        public_url="https://demo-cassiel.trycloudflare.com",
        model_id="qwen3-8b-abliterated",
        resolved_repo="huihui-ai/Huihui-Qwen3-8B-abliterated-v2",
        admin_password_hint="masked",
        keys=db.list_api_keys(),
        environment="kaggle",
        session_api_key_hint="(masked in batch logs)",
        context_limit=8192,
        max_output_tokens=4096,
        max_model_context=40960,
    )
    assert "Cassiel Local AI" in html_out
    assert "panel-test-key" in html_out
    assert "cassiel-local" in html_out
    assert "https://demo-cassiel.trycloudflare.com/v1" in html_out
    assert "8192" in html_out
    assert "4096" in html_out
    assert issued["api_key"] not in html_out  # Never leak plaintext key in summary HTML
