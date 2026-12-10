"""Validate local Python environment, project structure, and Kaggle CLI readiness."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime.environment import collect_runtime_diagnostics


REQUIRED_DIRS = [
    "notebooks",
    "src/inference",
    "src/api",
    "src/auth",
    "src/database",
    "src/runtime",
    "src/common",
    "frontend/components",
    "frontend/pages",
    "frontend/styles",
    "tests",
    "docs",
    "scripts",
    "kaggle",
]


def main() -> int:
    missing = [d for d in REQUIRED_DIRS if not (PROJECT_ROOT / d).is_dir()]
    if missing:
        print("Missing project directories:", missing, file=sys.stderr)
        return 1

    for mod in ["fastapi", "uvicorn", "pydantic", "httpx", "nbformat", "pytest"]:
        try:
            importlib.import_module(mod)
        except ImportError as exc:
            print(f"Missing Python package {mod}: {exc}", file=sys.stderr)
            return 1

    diag = collect_runtime_diagnostics(PROJECT_ROOT)
    print("Runtime Diagnostics:", json.dumps(diag.to_dict(), indent=2))

    res = subprocess.run(["kaggle", "--version"], capture_output=True, text=True, check=False)
    print("Kaggle CLI:", res.stdout.strip() or res.stderr.strip())
    return 0 if res.returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
