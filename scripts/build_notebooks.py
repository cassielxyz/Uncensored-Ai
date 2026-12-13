"""Generate self-contained Cassiel Local AI notebooks for Kaggle and Google Colab."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _md_cell(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def _code_cell(code: str, tags: List[str] | None = None) -> nbf.NotebookNode:
    cell = nbf.v4.new_code_cell(code.strip() + "\n")
    if tags:
        cell.metadata["tags"] = tags
    return cell


def _write_module_block(rel_path: str, content: str) -> str:
    """Emit deterministic Python snippet writing a file into APP_ROOT."""
    return (
        f"_target = APP_ROOT / {rel_path!r}\n"
        f"_target.parent.mkdir(parents=True, exist_ok=True)\n"
        f"_target.write_text({content!r}, encoding='utf-8')\n"
        f"print('Wrote:', _target)"
    )


def build_notebook(target: str) -> nbf.NotebookNode:
    """Build either 'kaggle' or 'colab' self-contained 24-section notebook."""
    assert target in {"kaggle", "colab"}
    is_kaggle = target == "kaggle"

    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {
        "name": "python",
        "version": "3.10.0",
    }
    if is_kaggle:
        nb.metadata["kaggle"] = {
            "accelerator": "nvidiaTeslaT4",
            "isGpuEnabled": True,
            "isInternetEnabled": True,
            "language": "python",
            "kernelType": "notebook",
        }
    else:
        nb.metadata["colab"] = {
            "provenance": [],
            "gpuType": "T4",
            "accelerator": "GPU",
        }

    cells: List[nbf.NotebookNode] = []

    # 01. Welcome and instructions
    env_label = "Kaggle GPU (T4 x2 / P100 / L4)" if is_kaggle else "Google Colab GPU (T4 / L4 / A100)"
    policy_note = (
        "- **Tunneling Policy:** Set `CASSIEL_ALLOW_TUNNEL=1` only in interactive personal sessions; temporary notebook URLs expire when the session ends."
        if is_kaggle
        else "- **Colab Policy Compliance:** Free Colab runtimes must not be used for persistent public web hosting or proxies. By default this notebook runs in interactive + localhost testing mode. Google Drive caching is optional."
    )
    cells.append(
        _md_cell(
            f"""# Cassiel Local AI — {env_label}

Self-hosted, uncensored coding & reasoning LLM platform built around **`huihui-ai/Qwen3-8B-abliterated`** (with automatic documented fallback to ungated **`huihui-ai/Huihui-Qwen3-8B-abliterated-v2`** when no `HF_TOKEN` is present).

### Features Included
- OpenAI-compatible REST & SSE Streaming API (`/v1/models`, `/v1/chat/completions`, `/v1/account/usage`)
- Cryptographically hashed `sk-cassiel-*` API keys (`secrets` + SHA-256) with expiry, rate limits, and token budgets
- Premium monochrome dark dashboard & AI Playground
- DeepSeek Harness, OpenCode, Cline, Roo Code, Continue, Python & JS SDK integration
{policy_note}"""
        )
    )

    # 02. Environment detection
    cells.append(_md_cell("## 02. Environment Detection\n\nConfigure runtime paths, workspace root, and optional platform integration."))
    if is_kaggle:
        env_init = """import os
import shutil
import sys
from pathlib import Path

APP_ROOT = Path("/kaggle/working/cassiel_app") if Path("/kaggle/working").exists() else Path.cwd() / "cassiel_app"
APP_ROOT.mkdir(parents=True, exist_ok=True)
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

# Load optional HF_TOKEN from Kaggle Secrets without printing it
if not os.environ.get("HF_TOKEN"):
    try:
        from kaggle_secrets import UserSecretsClient
        _hf_secret = UserSecretsClient().get_secret("HF_TOKEN")
        if _hf_secret:
            os.environ["HF_TOKEN"] = _hf_secret
    except Exception:
        pass

IS_KAGGLE_BATCH = os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "").lower() == "batch"

# One-time persistent cache in Interactive mode (enable Kaggle Settings -> Persistence -> Files only)
# Batch commits keep /tmp/cassiel_hf_cache so kernel outputs stay small.
WHEEL_CACHE = None
if Path("/kaggle/working").exists() and not IS_KAGGLE_BATCH:
    _persist_hf = Path("/kaggle/working/cassiel_hf_cache")
    _free_gb = shutil.disk_usage("/kaggle/working").free / (1024**3)
    if _persist_hf.exists() or _free_gb >= 25.0:
        _persist_hf.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(_persist_hf))
        WHEEL_CACHE = Path("/kaggle/working/cassiel_wheels")
        WHEEL_CACHE.mkdir(parents=True, exist_ok=True)
    else:
        os.environ.setdefault("HF_HOME", "/tmp/cassiel_hf_cache")
        WHEEL_CACHE = Path("/tmp/cassiel_wheels")
        WHEEL_CACHE.mkdir(parents=True, exist_ok=True)
elif Path("/kaggle/working").exists():
    os.environ.setdefault("HF_HOME", "/tmp/cassiel_hf_cache")

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

KEEP_SERVER_RUNNING = (not IS_KAGGLE_BATCH) if "CASSIEL_KEEP_ALIVE" not in os.environ else (os.environ.get("CASSIEL_KEEP_ALIVE") == "1")
ENABLE_PUBLIC_TUNNEL = (not IS_KAGGLE_BATCH) if "CASSIEL_ALLOW_TUNNEL" not in os.environ else (os.environ.get("CASSIEL_ALLOW_TUNNEL") == "1")

print("APP_ROOT:", APP_ROOT)
print("HF_HOME:", os.environ.get("HF_HOME"))
print("WHEEL_CACHE:", WHEEL_CACHE)
print("HF_TOKEN configured:", bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")))
print("IS_KAGGLE_BATCH:", IS_KAGGLE_BATCH)
print("KEEP_SERVER_RUNNING:", KEEP_SERVER_RUNNING)
print("ENABLE_PUBLIC_TUNNEL:", ENABLE_PUBLIC_TUNNEL)"""
    else:
        env_init = """import os
import shutil
import sys
from pathlib import Path

APP_ROOT = Path("/content/cassiel_app") if Path("/content").exists() else Path.cwd() / "cassiel_app"
APP_ROOT.mkdir(parents=True, exist_ok=True)
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

# Load optional HF_TOKEN from Colab Secrets without printing it
if not os.environ.get("HF_TOKEN"):
    try:
        from google.colab import userdata
        _hf_secret = userdata.get("HF_TOKEN")
        if _hf_secret:
            os.environ["HF_TOKEN"] = _hf_secret
    except Exception:
        pass

# One-time Google Drive cache for model weights & pip wheels (never store API keys or admin DB in Drive)
USE_GOOGLE_DRIVE_CACHE = True
WHEEL_CACHE = None
if USE_GOOGLE_DRIVE_CACHE and Path("/content").exists():
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        _drive_root = Path("/content/drive/MyDrive")
        _drive_hf = _drive_root / "cassiel_hf_cache"
        _drive_free_gb = shutil.disk_usage(_drive_root).free / (1024**3)
        if _drive_hf.exists() or _drive_free_gb >= 17.5:
            _drive_hf.mkdir(parents=True, exist_ok=True)
            os.environ["HF_HOME"] = str(_drive_hf)
            WHEEL_CACHE = _drive_root / "cassiel_wheels"
            WHEEL_CACHE.mkdir(parents=True, exist_ok=True)
            print(f"Using persistent Google Drive cache ({_drive_free_gb:.1f} GiB free).")
        else:
            print(f"Google Drive has {_drive_free_gb:.1f} GiB free (<17.5 GiB needed); falling back to /content cache.")
    except Exception as exc:
        print("Drive mount skipped; using session /content cache:", exc)

os.environ.setdefault("HF_HOME", "/content/cassiel_hf_cache" if Path("/content").exists() else str(APP_ROOT / "hf_cache"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Colab Free Tier Policy: free Colab prohibits external web-service hosting/proxies.
# Set COLAB_PAID_PLAN_AUTHORIZED = True only if you are on a paid Colab plan that permits external endpoints.
COLAB_PAID_PLAN_AUTHORIZED = False
if COLAB_PAID_PLAN_AUTHORIZED:
    os.environ["CASSIEL_COLAB_PAID_AUTHORIZED"] = "1"
    os.environ["CASSIEL_ALLOW_TUNNEL"] = "1"

IS_KAGGLE_BATCH = False
KEEP_SERVER_RUNNING = os.environ.get("CASSIEL_KEEP_ALIVE", "1") == "1"
ENABLE_PUBLIC_TUNNEL = COLAB_PAID_PLAN_AUTHORIZED

print("APP_ROOT:", APP_ROOT)
print("HF_HOME:", os.environ.get("HF_HOME"))
print("WHEEL_CACHE:", WHEEL_CACHE)
print("HF_TOKEN configured:", bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")))
print("KEEP_SERVER_RUNNING:", KEEP_SERVER_RUNNING)
print("ENABLE_PUBLIC_TUNNEL:", ENABLE_PUBLIC_TUNNEL)"""
    cells.append(_code_cell(env_init))

    # 03. Hardware diagnostics (write src/common + src/runtime first)
    cells.append(_md_cell("## 03. Hardware & Runtime Diagnostics\n\nWrite runtime detection modules and inspect actual GPUs, VRAM, CUDA, RAM, and disk."))
    rt_code = "\n\n".join(
        [
            _write_module_block("src/__init__.py", _read_text(SRC_DIR / "__init__.py")),
            _write_module_block("src/common/__init__.py", _read_text(SRC_DIR / "common" / "__init__.py")),
            _write_module_block("src/common/config.py", _read_text(SRC_DIR / "common" / "config.py")),
            _write_module_block("src/common/schemas.py", _read_text(SRC_DIR / "common" / "schemas.py")),
            _write_module_block("src/runtime/__init__.py", _read_text(SRC_DIR / "runtime" / "__init__.py")),
            _write_module_block("src/runtime/environment.py", _read_text(SRC_DIR / "runtime" / "environment.py")),
            _write_module_block("src/runtime/tunnel.py", _read_text(SRC_DIR / "runtime" / "tunnel.py")),
            _write_module_block("src/runtime/notebook_panel.py", _read_text(SRC_DIR / "runtime" / "notebook_panel.py")),
            """import json
from src.runtime.environment import collect_runtime_diagnostics

DIAGNOSTICS = collect_runtime_diagnostics(APP_ROOT)
print(json.dumps(DIAGNOSTICS.to_dict(), indent=2))""",
        ]
    )
    cells.append(_code_cell(rt_code))

    # 04. Dependency installation
    cells.append(_md_cell("## 04. Dependency Installation\n\nInstall missing runtime packages while preserving the pre-configured PyTorch/CUDA stack."))
    cells.append(
        _code_cell(
            """import importlib.util
import subprocess
import sys

def _pkg_version(name: str) -> str | None:
    try:
        from importlib import metadata
        return metadata.version(name)
    except Exception:
        return None

def _ver_lt(installed: Optional[str], minimum: str) -> bool:
    if not installed:
        return True
    try:
        from packaging.version import Version

        return Version(installed) < Version(minimum)
    except Exception:
        def _tup(v: str):
            return tuple(int(p) for p in v.split(".")[:3] if p.isdigit())
        return _tup(installed) < _tup(minimum)

REQUIRED_INSTALLS = []
checks = [
    ("transformers", "transformers", "4.52.4", "transformers>=4.52.4"),
    ("accelerate", "accelerate", "1.2.0", "accelerate>=1.2.0"),
    ("bitsandbytes", "bitsandbytes", "0.45.0", "bitsandbytes>=0.45.0"),
    ("huggingface_hub", "huggingface_hub", "0.27.0", "huggingface_hub>=0.27.0"),
    ("fastapi", "fastapi", "0.115.0", "fastapi>=0.115.0"),
    ("uvicorn", "uvicorn", "0.30.0", "uvicorn>=0.30.0"),
    ("openai", "openai", "1.50.0", "openai>=1.50.0"),
    ("httpx", "httpx", "0.27.0", "httpx>=0.27.0"),
    ("sse_starlette", "sse-starlette", "2.0.0", "sse-starlette>=2.0.0"),
    ("ipywidgets", "ipywidgets", "8.0.0", "ipywidgets>=8.0.0"),
    ("safetensors", "safetensors", "0.4.3", "safetensors>=0.4.3"),
    ("sentencepiece", "sentencepiece", "0.2.0", "sentencepiece>=0.2.0"),
]

for mod, pkg_name, min_ver, spec in checks:
    if importlib.util.find_spec(mod) is None:
        REQUIRED_INSTALLS.append(spec)
    elif _ver_lt(_pkg_version(pkg_name), min_ver):
        REQUIRED_INSTALLS.append(spec)

if REQUIRED_INSTALLS:
    print("Installing:", REQUIRED_INSTALLS)
    _installed_offline = False
    if WHEEL_CACHE is not None and any(WHEEL_CACHE.glob("*.whl")):
        try:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", str(WHEEL_CACHE), *REQUIRED_INSTALLS]
            )
            _installed_offline = True
            print("Installed from local wheel cache:", WHEEL_CACHE)
        except Exception:
            print("Local wheel cache incomplete; fetching missing wheels...")
    if not _installed_offline:
        if WHEEL_CACHE is not None:
            subprocess.check_call([sys.executable, "-m", "pip", "download", "-q", "-d", str(WHEEL_CACHE), *REQUIRED_INSTALLS])
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", str(WHEEL_CACHE), *REQUIRED_INSTALLS]
            )
        else:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *REQUIRED_INSTALLS])
else:
    print("All required dependencies are already satisfied.")"""
        )
    )

    # 05. Dependency compatibility checks
    cells.append(_md_cell("## 05. Dependency Compatibility Checks\n\nVerify PyTorch, CUDA, Transformers, BitsAndBytes, FastAPI, and OpenAI SDK versions."))
    cells.append(
        _code_cell(
            """from importlib import metadata
import torch
import transformers
import fastapi
import openai

for pkg in ["torch", "transformers", "accelerate", "bitsandbytes", "fastapi", "uvicorn", "pydantic", "openai", "httpx"]:
    try:
        print(f"{pkg}: {metadata.version(pkg)}")
    except Exception:
        print(f"{pkg}: NOT INSTALLED")

print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Device count:", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")"""
        )
    )

    # 06. Model configuration & 07. Inference backend preflight
    cells.append(_md_cell("## 06. Model Configuration\n\nCheck local attached inputs/caches first, then Hugging Face accessibility for `huihui-ai/Qwen3-8B-abliterated` with documented fallback to `huihui-ai/Huihui-Qwen3-8B-abliterated-v2`."))
    cells.append(
        _code_cell(
            "\n\n".join(
                [
                    _write_module_block("src/inference/__init__.py", _read_text(SRC_DIR / "inference" / "__init__.py")),
                    _write_module_block("src/inference/backend.py", _read_text(SRC_DIR / "inference" / "backend.py")),
                    """from src.common.config import CassielConfig
from src.inference.backend import TransformersInferenceBackend

CONFIG = CassielConfig()
BACKEND = TransformersInferenceBackend(
    requested_repo_id=CONFIG.primary_model_repo,
    public_model_id=CONFIG.public_model_id,
    fallback_repos=CONFIG.fallback_repos,
    cache_dir=os.environ.get("HF_HOME"),
)
RESOLVED_MODEL_REPO, FALLBACK_USED, FALLBACK_REASON, LOCAL_ONLY_CACHE = BACKEND._resolve_accessible_repo()
print("Selected model source:", RESOLVED_MODEL_REPO)
print("Using local cache / zero download:", LOCAL_ONLY_CACHE)
if FALLBACK_USED and FALLBACK_REASON:
    print("Fallback reason:", FALLBACK_REASON)""",
                ]
            )
        )
    )

    # 07. Model download & cache status
    cells.append(_md_cell("## 07. Model Download & Cache Verification\n\nVerify whether weights are already cached on disk or download once into `HF_HOME`."))
    cells.append(
        _code_cell(
            """print("Inference backend initialized for:", RESOLVED_MODEL_REPO)
print("HF_HOME cache directory:", os.environ.get("HF_HOME"))
print("Offline cache hit:", LOCAL_ONLY_CACHE)"""
        )
    )

    cells.append(_md_cell("## 08. Model Loading\n\nLoad the model onto GPU(s) using 4-bit NF4 quantization when CUDA is available."))
    cells.append(
        _code_cell(
            """from dataclasses import asdict
import json

MODEL_STATUS = BACKEND.load()
print(json.dumps(asdict(MODEL_STATUS), indent=2))"""
        )
    )

    # 09. Model inference tests
    cells.append(_md_cell("## 09. Model Inference Tests (Coding & Reasoning)\n\nVerify real GPU inference with both a coding task and a reasoning task."))
    cells.append(
        _code_cell(
            """from src.inference.backend import GenerationParams

coding_res = BACKEND.generate(
    [
        {"role": "system", "content": "You are a concise senior Python engineer."},
        {"role": "user", "content": "Write a Python function is_palindrome(s: str) -> bool with docstring."},
    ],
    GenerationParams(temperature=0.4, max_new_tokens=160, enable_thinking=False),
)
print("=== CODING TEST ===")
print("Tokens:", coding_res.prompt_tokens, "->", coding_res.completion_tokens)
print(coding_res.text[:600])

reasoning_res = BACKEND.generate(
    [
        {"role": "user", "content": "If a server handles 120 requests per minute, how many requests does it handle in 45 seconds? Show brief reasoning."},
    ],
    GenerationParams(temperature=0.4, max_new_tokens=180, enable_thinking=True),
)
print("\\n=== REASONING TEST ===")
print("Tokens:", reasoning_res.prompt_tokens, "->", reasoning_res.completion_tokens)
print(reasoning_res.text[:600])
assert len(coding_res.text.strip()) > 0 and len(reasoning_res.text.strip()) > 0"""
        )
    )

    # 10. Database initialization
    cells.append(_md_cell("## 10. Database Initialization\n\nInitialize SQLite schema (`api_keys`, `api_usage`, `admin_settings`, `app_settings`) with foreign keys and indexes."))
    db_code = "\n\n".join(
        [
            _write_module_block("src/database/__init__.py", _read_text(SRC_DIR / "database" / "__init__.py")),
            _write_module_block("src/database/db.py", _read_text(SRC_DIR / "database" / "db.py")),
            """from src.common.config import resolve_runtime_paths
from src.runtime.environment import detect_environment
from src.database.db import DatabaseManager

PATHS = resolve_runtime_paths(detect_environment(), custom_base=str(APP_ROOT))
DB = DatabaseManager(PATHS.db_path)
print("SQLite initialized at:", PATHS.db_path)""",
        ]
    )
    cells.append(_code_cell(db_code))

    # 11. Authentication
    cells.append(_md_cell("## 11. Authentication Setup\n\nInitialize scrypt password hashing and session signing without hardcoded credentials."))
    auth_code = "\n\n".join(
        [
            _write_module_block("src/auth/__init__.py", _read_text(SRC_DIR / "auth" / "__init__.py")),
            _write_module_block("src/auth/security.py", _read_text(SRC_DIR / "auth" / "security.py")),
            """from src.auth.security import AuthService

AUTH = AuthService(DB, default_rpm=CONFIG.default_rate_limit_rpm)
INITIAL_ADMIN_PW = AUTH.ensure_admin_initialized()
if INITIAL_ADMIN_PW:
    NOTEBOOK_ADMIN_PASSWORD = INITIAL_ADMIN_PW
    if IS_KAGGLE_BATCH:
        # During automated Kaggle batch runs, keep credential out of saved notebook logs
        print("One-time administrator password initialized in memory (masked in batch logs).")
    else:
        print("One-time administrator password (save now):", NOTEBOOK_ADMIN_PASSWORD)
else:
    NOTEBOOK_ADMIN_PASSWORD = globals().get("NOTEBOOK_ADMIN_PASSWORD") or os.environ.get("CASSIEL_ADMIN_PASSWORD", "")
    print("Existing administrator credentials loaded from SQLite.")""",
        ]
    )
    cells.append(_code_cell(auth_code))

    # 12. API-key management
    cells.append(_md_cell("## 12. API-Key Management Verification\n\nVerify `sk-cassiel-*` key generation, SHA-256 hashing, and zero plaintext persistence in SQLite."))
    cells.append(
        _code_cell(
            """issued = AUTH.create_api_key("notebook-verification-key", expires_in_days=7, request_limit=500, token_limit=500000)
TEST_API_KEY = issued["api_key"]
TEST_KEY_ID = issued["metadata"]["id"]
assert TEST_API_KEY.startswith("sk-cassiel-")

raw_rows = DB.list_api_keys()
assert any(r["id"] == TEST_KEY_ID for r in raw_rows)
print("Issued test API key prefix:", issued["metadata"]["key_prefix"], "| ID:", TEST_KEY_ID)"""
        )
    )

    # 13. Inference backend (queue & multi-turn verification)
    cells.append(_md_cell("## 13. Inference Backend Multi-Turn Check\n\nConfirm multi-turn conversation state and parameter handling."))
    cells.append(
        _code_cell(
            """multi_res = BACKEND.generate(
    [
        {"role": "user", "content": "Remember the project name is Cassiel."},
        {"role": "assistant", "content": "Understood, the project name is Cassiel."},
        {"role": "user", "content": "What is the project name? Reply in one sentence."},
    ],
    GenerationParams(temperature=0.1, max_new_tokens=128, enable_thinking=False),
)
print("Multi-turn reply:", multi_res.text.strip())
assert "cassiel" in multi_res.text.lower()"""
        )
    )

    # 14. FastAPI server & frontend assets
    cells.append(_md_cell("## 14. FastAPI Server & Dashboard Assets\n\nInstall API gateway modules and embedded frontend assets."))
    api_code = "\n\n".join(
        [
            _write_module_block("src/api/__init__.py", _read_text(SRC_DIR / "api" / "__init__.py")),
            _write_module_block("src/api/ui_loader.py", _read_text(SRC_DIR / "api" / "ui_loader.py")),
            _write_module_block("src/api/app.py", _read_text(SRC_DIR / "api" / "app.py")),
            _write_module_block("frontend/styles/tokens.css", _read_text(FRONTEND_DIR / "styles" / "tokens.css")),
            _write_module_block("frontend/styles/app.css", _read_text(FRONTEND_DIR / "styles" / "app.css")),
            _write_module_block("frontend/pages/index.html", _read_text(FRONTEND_DIR / "pages" / "index.html")),
            _write_module_block("frontend/components/app.js", _read_text(FRONTEND_DIR / "components" / "app.js")),
            """from src.api.app import create_app

APP = create_app(config=CONFIG, db=DB, backend=BACKEND, paths=PATHS, auto_load_model=False)
print("FastAPI app created with routes:", len(APP.routes))""",
        ]
    )
    cells.append(_code_cell(api_code))

    # 15. FastAPI Gateway & Tunnel Startup (interactive panels render at the very bottom cell)
    cells.append(_md_cell("## 15. FastAPI Gateway & Tunnel Startup\n\nStart Uvicorn safely in a background thread (and auto-start Quick Tunnel where permitted). Interactive control panels render in the final cell at the bottom of the notebook."))
    cells.append(
        _code_cell(
            """import threading
import time
import httpx
import uvicorn
from src.runtime.environment import evaluate_tunnel_policy

if globals().get("_CASSIEL_SERVER") is not None:
    _CASSIEL_SERVER.should_exit = True
    if globals().get("_SERVER_THREAD") is not None and _SERVER_THREAD.is_alive():
        _SERVER_THREAD.join(timeout=5.0)

_UVICORN_CFG = uvicorn.Config(APP, host="127.0.0.1", port=CONFIG.port, log_level="warning")
_CASSIEL_SERVER = uvicorn.Server(_UVICORN_CFG)
_SERVER_THREAD = threading.Thread(target=_CASSIEL_SERVER.run, daemon=True)
_SERVER_THREAD.start()

BASE_HTTP_URL = f"http://127.0.0.1:{CONFIG.port}"
for _ in range(40):
    try:
        r = httpx.get(f"{BASE_HTTP_URL}/health", timeout=2.0)
        if r.status_code == 200:
            print("Gateway live at:", BASE_HTTP_URL, "->", r.json())
            break
    except Exception:
        time.sleep(0.25)
else:
    raise RuntimeError("FastAPI server failed to become ready.")

_tun_ok, _ = evaluate_tunnel_policy(DIAGNOSTICS.environment)
if ENABLE_PUBLIC_TUNNEL and _tun_ok and not APP.state.tunnel.status().online:
    APP.state.tunnel.start(wait_seconds=20.0)
    print("Quick Tunnel URL:", APP.state.tunnel.status().public_url)"""
        )
    )

    # 16. Dashboard tests
    cells.append(_md_cell("## 16. Dashboard Functional Tests\n\nVerify HTML, CSS, JS assets, administrator login, overview telemetry, and key management APIs."))
    cells.append(
        _code_cell(
            """for asset_path in ["/", "/assets/tokens.css", "/assets/app.css", "/assets/app.js"]:
    resp = httpx.get(f"{BASE_HTTP_URL}{asset_path}", timeout=5.0)
    assert resp.status_code == 200, f"Failed asset {asset_path}: {resp.status_code}"

# Verify unauthenticated admin route fails with 401
assert httpx.get(f"{BASE_HTTP_URL}/api/admin/overview", timeout=5.0).status_code == 401

# Sign in via admin endpoint (or reuse existing session secret if DB predates this session)
if NOTEBOOK_ADMIN_PASSWORD:
    login_resp = httpx.post(
        f"{BASE_HTTP_URL}/api/admin/auth/login",
        json={"password": NOTEBOOK_ADMIN_PASSWORD},
        timeout=5.0,
    )
    assert login_resp.status_code == 200
    ADMIN_TOKEN = login_resp.json()["admin_token"]
else:
    ADMIN_TOKEN = AUTH.issue_admin_token(ttl_seconds=3600)
    print("Reusing existing DB admin credentials; issued in-session admin token for verification.")
admin_hdr = {"X-Cassiel-Admin-Token": ADMIN_TOKEN}

ov = httpx.get(f"{BASE_HTTP_URL}/api/admin/overview", headers=admin_hdr, timeout=5.0)
assert ov.status_code == 200
assert ov.json()["model"]["loaded"] is True
print("Dashboard telemetry verified. Model:", ov.json()["model"]["resolved_repo_id"])"""
        )
    )

    # 17. Runtime-specific external access checks
    cells.append(_md_cell("## 17. Runtime-Specific External Access & Policy Checks\n\nInspect platform tunnel policy and active Cloudflare Quick Tunnel URL."))
    cells.append(
        _code_cell(
            """from src.runtime.environment import evaluate_tunnel_policy

tunnel_allowed, policy_msg = evaluate_tunnel_policy(DIAGNOSTICS.environment)
print("Tunnel allowed by policy:", tunnel_allowed)
print("Policy note:", policy_msg)

PUBLIC_API_BASE = BASE_HTTP_URL
existing_tun = APP.state.tunnel.status()
if existing_tun.online and existing_tun.public_url:
    PUBLIC_API_BASE = existing_tun.public_url
    print("Active Quick Tunnel URL:", PUBLIC_API_BASE)
else:
    print("Tunnel offline; running in localhost API mode:", PUBLIC_API_BASE)"""
        )
    )

    # 18. API health checks & auth rejection checks
    cells.append(_md_cell("## 18. API Health & Authentication Checks\n\nTest `/health`, `/v1/health`, `/v1/models`, and rejection of missing/invalid/revoked/admin tokens."))
    cells.append(
        _code_cell(
            """assert httpx.get(f"{BASE_HTTP_URL}/health", timeout=5.0).status_code == 200
assert httpx.get(f"{BASE_HTTP_URL}/v1/health", timeout=5.0).status_code == 200
assert httpx.get(f"{BASE_HTTP_URL}/v1/models", timeout=5.0).status_code == 401
assert httpx.get(f"{BASE_HTTP_URL}/v1/models", headers={"Authorization": "Bearer sk-cassiel-invalid"}, timeout=5.0).status_code == 401
assert httpx.get(f"{BASE_HTTP_URL}/v1/models", headers={"Authorization": f"Bearer {ADMIN_TOKEN}"}, timeout=5.0).status_code == 401

models_resp = httpx.get(
    f"{BASE_HTTP_URL}/v1/models",
    headers={"Authorization": f"Bearer {TEST_API_KEY}"},
    timeout=5.0,
)
assert models_resp.status_code == 200
print("/v1/models response:", models_resp.json())"""
        )
    )

    # 19. OpenAI SDK tests
    cells.append(_md_cell("## 19. Official OpenAI SDK Integration Test\n\nVerify compatibility with `openai.OpenAI` client against `/v1/chat/completions`."))
    cells.append(
        _code_cell(
            """from openai import OpenAI

client = OpenAI(api_key=TEST_API_KEY, base_url=f"{BASE_HTTP_URL}/v1")
sdk_resp = client.chat.completions.create(
    model=MODEL_STATUS.public_model_id,
    messages=[{"role": "user", "content": "Write a one-line Python lambda that squares a number."}],
    max_tokens=80,
    temperature=0.3,
)
sdk_text = sdk_resp.choices[0].message.content
print("OpenAI SDK completion:", sdk_text)
assert len(sdk_text.strip()) > 0 and sdk_resp.usage.total_tokens > 0"""
        )
    )

    # 20. Streaming tests
    cells.append(_md_cell("## 20. SSE Streaming Test\n\nVerify incremental token streaming and `[DONE]` termination via OpenAI SDK and raw SSE."))
    cells.append(
        _code_cell(
            """chunks = []
stream = client.chat.completions.create(
    model=MODEL_STATUS.public_model_id,
    messages=[{"role": "user", "content": "Count from 1 to 5 separated by commas."}],
    max_tokens=60,
    temperature=0.2,
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        chunks.append(chunk.choices[0].delta.content)

joined = "".join(chunks)
print(f"Streamed {len(chunks)} chunks -> {joined!r}")
assert len(chunks) >= 1 and len(joined.strip()) > 0

# Verify raw SSE ends with [DONE]
with httpx.stream(
    "POST",
    f"{BASE_HTTP_URL}/v1/chat/completions",
    headers={"Authorization": f"Bearer {TEST_API_KEY}"},
    json={
        "model": MODEL_STATUS.public_model_id,
        "messages": [{"role": "user", "content": "Say OK"}],
        "max_tokens": 16,
        "stream": True,
    },
    timeout=60.0,
) as sse_r:
    assert sse_r.status_code == 200
    assert "text/event-stream" in sse_r.headers.get("content-type", "")
    raw_lines = [ln for ln in sse_r.iter_lines() if ln]
    assert raw_lines[-1] == "data: [DONE]"
print("Raw SSE [DONE] verified.")"""
        )
    )

    # 21. DeepSeek Harness configuration guide
    cells.append(_md_cell("## 21. DeepSeek Harness Configuration Output\n\nDisplay copyable configuration for DeepSeek Harness (secret key masked)."))
    cells.append(
        _code_cell(
            """dsh_config = {
    "provider_name": "Cassiel Local AI",
    "provider_id": "cassiel-local",
    "api_protocol": "OpenAI Chat Completions (openai-completions)",
    "base_url": f"{PUBLIC_API_BASE}/v1",
    "api_key": "YOUR-GENERATED-SK-CASSIEL-KEY",
    "model_id": MODEL_STATUS.public_model_id,
}
print(json.dumps(dsh_config, indent=2))"""
        )
    )

    # 22. Security validation
    cells.append(_md_cell("## 22. Security Validation\n\nVerify API key revocation, SQLite plaintext-secret absence, and usage accounting."))
    cells.append(
        _code_cell(
            """import sqlite3

# Verify revoked key is rejected immediately
rev_resp = httpx.post(f"{BASE_HTTP_URL}/api/admin/keys/{TEST_KEY_ID}/revoke", headers=admin_hdr, timeout=5.0)
assert rev_resp.status_code == 200
assert httpx.get(f"{BASE_HTTP_URL}/v1/models", headers={"Authorization": f"Bearer {TEST_API_KEY}"}, timeout=5.0).status_code == 401

# Verify plaintext key does not appear anywhere in SQLite
conn = sqlite3.connect(PATHS.db_path)
dump = "\\n".join(conn.iterdump())
conn.close()
assert TEST_API_KEY not in dump, "Plaintext API key leaked in SQLite!"
print("Security validation passed: revoked key rejected and zero plaintext keys stored.")"""
        )
    )

    # 23. Runtime diagnostics & output artifact
    cells.append(_md_cell("## 23. Runtime Diagnostics & Verification Report\n\nPersist non-sensitive execution metrics to `cassiel_run_report.json` for Kaggle output inspection."))
    cells.append(
        _code_cell(
            """analytics_snapshot = DB.get_analytics_summary(limit=20)
report = {
    "environment": DIAGNOSTICS.environment,
    "gpu_count": DIAGNOSTICS.gpu_count,
    "gpus": [asdict(g) for g in DIAGNOSTICS.gpus],
    "ram_total_gb": DIAGNOSTICS.ram_total_gb,
    "disk_free_gb": DIAGNOSTICS.disk_free_gb,
    "model": asdict(BACKEND.status()),
    "analytics": {
        "total_requests": analytics_snapshot["total_requests"],
        "successful_requests": analytics_snapshot["successful_requests"],
        "failed_requests": analytics_snapshot["failed_requests"],
        "total_tokens": analytics_snapshot["total_tokens"],
        "avg_response_time_ms": analytics_snapshot["avg_response_time_ms"],
    },
    "tests_passed": [
        "hardware_diagnostics",
        "model_loading",
        "coding_inference",
        "reasoning_inference",
        "multi_turn_inference",
        "dashboard_assets_and_auth",
        "openai_sdk_completion",
        "sse_streaming_done",
        "revoked_key_rejection",
        "sqlite_plaintext_absence",
    ],
}

output_root = Path("/kaggle/working") if Path("/kaggle/working").exists() else APP_ROOT
report_path = output_root / "cassiel_run_report.json"
report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
print("Saved verification report to:", report_path)
print(json.dumps(report, indent=2))"""
        )
    )

    # 24. Final Control Plane, Chatbot, API Key Manager & DeepSeek Harness Panel (at the bottom of the notebook)
    cells.append(_md_cell("## 24. Cassiel Control Plane, Chatbot, API Keys & DeepSeek Harness\n\nAll tests complete. In interactive sessions, the server remains active and your **AI Chat**, **API Keys**, **Web Dashboard**, and **DeepSeek Harness** configuration render right here at the bottom of the notebook."))
    cells.append(
        _code_cell(
            """from src.runtime.notebook_panel import launch_notebook_panel

if KEEP_SERVER_RUNNING:
    launch_notebook_panel(
        app=APP,
        backend=BACKEND,
        db=DB,
        auth=AUTH,
        config=CONFIG,
        base_url=BASE_HTTP_URL,
        admin_password=NOTEBOOK_ADMIN_PASSWORD,
        embed_colab_iframe=(DIAGNOSTICS.environment == "colab"),
        auto_start_tunnel=ENABLE_PUBLIC_TUNNEL,
    )
    print("Interactive server active. Run `APP.state.tunnel.stop(); _CASSIEL_SERVER.should_exit = True` when finished.")
else:
    launch_notebook_panel(
        app=APP,
        backend=BACKEND,
        db=DB,
        auth=AUTH,
        config=CONFIG,
        base_url=BASE_HTTP_URL,
        admin_password=NOTEBOOK_ADMIN_PASSWORD,
        embed_colab_iframe=False,
        auto_start_tunnel=False,
    )
    APP.state.tunnel.stop()
    if globals().get("_CASSIEL_SERVER") is not None:
        _CASSIEL_SERVER.should_exit = True
    BACKEND.shutdown()
    print("Cassiel Local AI verification complete and resources shut down cleanly.")"""
        )
    )

    nb.cells = cells
    return nb


def main() -> None:
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "kaggle": NOTEBOOKS_DIR / "Cassiel_Local_AI_Kaggle.ipynb",
        "colab": NOTEBOOKS_DIR / "Cassiel_Local_AI_Colab.ipynb",
    }
    for target, out_path in outputs.items():
        nb = build_notebook(target)
        with open(out_path, "w", encoding="utf-8") as fh:
            nbf.write(nb, fh)
        print(f"Generated {target} notebook -> {out_path} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
