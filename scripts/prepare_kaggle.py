"""Prepare and validate Kaggle metadata and notebook before CLI push."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KAGGLE_DIR = PROJECT_ROOT / "kaggle"
META_PATH = KAGGLE_DIR / "kernel-metadata.json"


def main() -> int:
    if not META_PATH.exists():
        print(f"Missing metadata: {META_PATH}", file=sys.stderr)
        return 1

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    required_fields = [
        "id",
        "title",
        "code_file",
        "language",
        "kernel_type",
        "is_private",
        "enable_gpu",
        "enable_internet",
    ]
    for field in required_fields:
        if field not in meta:
            print(f"Metadata missing field: {field}", file=sys.stderr)
            return 1

    code_file = (KAGGLE_DIR / meta["code_file"]).resolve()
    if not code_file.is_file():
        print(f"Referenced code_file not found: {code_file}", file=sys.stderr)
        return 1

    if meta.get("is_private") not in {True, "true"}:
        print("Refusing to prepare non-private Kaggle kernel without explicit authorization.", file=sys.stderr)
        return 1

    val_script = PROJECT_ROOT / "scripts" / "validate_notebooks.py"
    res = subprocess.run([sys.executable, str(val_script)], check=False)
    if res.returncode != 0:
        return res.returncode

    print(f"Kaggle package ready: id={meta['id']} code_file={code_file.name} private={meta['is_private']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
