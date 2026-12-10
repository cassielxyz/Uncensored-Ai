"""Validate generated Jupyter notebooks using nbformat, AST parsing, and secret scanning."""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path
from typing import List

import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

SECRET_PATTERNS = [
    re.compile(r"KGAT_[0-9a-fA-F]{16,}"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-cassiel-[A-Za-z0-9_-]{20,}"),
]

LOCAL_ONLY_PATTERNS = [
    re.compile(r"C:\\Users\\", re.IGNORECASE),
    re.compile(r"C:/Users/", re.IGNORECASE),
]


def validate_notebook(nb_path: Path) -> List[str]:
    errors: List[str] = []
    if not nb_path.exists():
        return [f"Missing notebook: {nb_path}"]

    raw_text = nb_path.read_text(encoding="utf-8")
    try:
        json.loads(raw_text)
    except json.JSONDecodeError as exc:
        errors.append(f"{nb_path.name}: Invalid JSON: {exc}")
        return errors

    try:
        nb = nbf.read(nb_path, as_version=4)
        nbf.validate(nb)
    except Exception as exc:
        errors.append(f"{nb_path.name}: nbformat validation failed: {exc}")
        return errors

    if len(nb.cells) < 20:
        errors.append(f"{nb_path.name}: Expected >= 20 cells, found {len(nb.cells)}")

    code_cell_idx = 0
    for idx, cell in enumerate(nb.cells):
        source = cell.get("source", "")
        for pat in SECRET_PATTERNS:
            if pat.search(source):
                errors.append(f"{nb_path.name} cell {idx}: Potential secret matched {pat.pattern}")
        for pat in LOCAL_ONLY_PATTERNS:
            if pat.search(source):
                errors.append(f"{nb_path.name} cell {idx}: Local-only Windows path found")

        if cell.cell_type == "code":
            code_cell_idx += 1
            try:
                ast.parse(source)
            except SyntaxError as exc:
                errors.append(f"{nb_path.name} code cell #{code_cell_idx} (index {idx}): SyntaxError: {exc}")

    size_mb = nb_path.stat().st_size / (1024 * 1024)
    if size_mb > 10.0:
        errors.append(f"{nb_path.name}: Notebook exceeds 10 MB ({size_mb:.2f} MB)")

    return errors


def main() -> int:
    notebooks = [
        NOTEBOOKS_DIR / "Cassiel_Local_AI_Kaggle.ipynb",
        NOTEBOOKS_DIR / "Cassiel_Local_AI_Colab.ipynb",
    ]
    all_errors: List[str] = []
    for nb_path in notebooks:
        errs = validate_notebook(nb_path)
        if errs:
            all_errors.extend(errs)
        else:
            nb = nbf.read(nb_path, as_version=4)
            size_kb = nb_path.stat().st_size / 1024
            print(f"PASS: {nb_path.name} ({len(nb.cells)} cells, {size_kb:.1f} KB)")

    if all_errors:
        for err in all_errors:
            print("FAIL:", err, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
