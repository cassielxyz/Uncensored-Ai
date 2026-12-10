"""Frontend asset loader supporting both filesystem frontend/ and embedded fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Dict


EMBEDDED_ASSETS: Dict[str, str] = {}


def load_frontend_asset(relative_path: str) -> tuple[str, str]:
    """Return (content, media_type) from frontend/ directory or embedded bundle."""
    frontend_root = Path(__file__).resolve().parents[2] / "frontend"
    candidate = (frontend_root / relative_path).resolve()
    if frontend_root.exists() and str(candidate).startswith(str(frontend_root.resolve())) and candidate.is_file():
        content = candidate.read_text(encoding="utf-8")
    elif relative_path in EMBEDDED_ASSETS:
        content = EMBEDDED_ASSETS[relative_path]
    else:
        raise FileNotFoundError(f"Frontend asset not found: {relative_path}")

    if relative_path.endswith(".css"):
        media_type = "text/css; charset=utf-8"
    elif relative_path.endswith(".js"):
        media_type = "application/javascript; charset=utf-8"
    else:
        media_type = "text/html; charset=utf-8"
    return content, media_type
