"""Optional temporary HTTPS tunnel manager (Cloudflare Quick Tunnel)."""

from __future__ import annotations

import os
import platform
import re
import shutil
import stat
import subprocess
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Optional

import httpx

from src.runtime.environment import evaluate_tunnel_policy


TRYCLOUDFLARE_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")


@dataclass
class TunnelStatus:
    """Live tunnel state exposed to dashboard and settings diagnostics."""

    enabled: bool
    permitted: bool
    online: bool
    public_url: Optional[str]
    provider: str
    policy_note: str
    last_checked_at: Optional[float]
    last_error: Optional[str] = None


class QuickTunnelManager:
    """Manage a temporary Cloudflare Quick Tunnel when explicitly permitted."""

    def __init__(self, target_port: int, env_name: str, bin_dir: Path) -> None:
        self.target_port = target_port
        self.env_name = env_name
        self.bin_dir = bin_dir
        self._process: Optional[subprocess.Popen[str]] = None
        self._public_url: Optional[str] = None
        self._last_error: Optional[str] = None
        self._last_checked_at: Optional[float] = None
        self._recent_logs: Deque[str] = deque(maxlen=12)
        self._lock = threading.Lock()
        self._reader_thread: Optional[threading.Thread] = None
        self._watchdog_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._wanted_running = False

    def _binary_path(self) -> Path:
        exe = shutil.which("cloudflared")
        if exe:
            return Path(exe)
        name = "cloudflared.exe" if os.name == "nt" else "cloudflared"
        return self.bin_dir / name

    def ensure_binary(self) -> Path:
        """Locate or download official cloudflared binary atomically on Linux x86_64/arm64."""
        path = self._binary_path()
        if path.exists():
            return path
        if os.name == "nt":
            raise RuntimeError(
                "cloudflared binary not found in PATH on Windows. Install cloudflared manually if tunneling locally."
            )
        arch = platform.machine().lower()
        suffix = "amd64" if arch in {"x86_64", "amd64"} else "arm64"
        url = f"https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-{suffix}"
        self.bin_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".tmp")
        try:
            with urllib.request.urlopen(url, timeout=30.0) as resp, open(tmp_path, "wb") as out_fh:
                shutil.copyfileobj(resp, out_fh)
            mode = tmp_path.stat().st_mode
            tmp_path.chmod(mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
            subprocess.run([str(tmp_path), "--version"], capture_output=True, timeout=10.0, check=True)
            os.replace(tmp_path, path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return path

    def start(self, wait_seconds: float = 20.0) -> TunnelStatus:
        """Start cloudflared quick tunnel if policy allows it (never holds _lock during network download)."""
        permitted, policy_note = evaluate_tunnel_policy(self.env_name)
        if not permitted:
            return TunnelStatus(
                enabled=False,
                permitted=False,
                online=False,
                public_url=None,
                provider="cloudflared",
                policy_note=policy_note,
                last_checked_at=time.time(),
                last_error="Tunnel blocked by runtime policy guard.",
            )

        with self._lock:
            if self._process and self._process.poll() is None and self._public_url:
                return self._status_locked()

        # Download outside _lock so stop() / lifespan shutdown never deadlocks
        try:
            binary = self.ensure_binary()
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
                return self._status_locked()

        with self._lock:
            self._stop_locked()
            self._stop_event.clear()
            self._wanted_running = True
            self._last_error = None
            self._recent_logs.clear()
            try:
                proc = subprocess.Popen(
                    [
                        str(binary),
                        "tunnel",
                        "--no-autoupdate",
                        "--protocol",
                        "http2",
                        "--url",
                        f"http://127.0.0.1:{self.target_port}",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                self._process = proc
            except Exception as exc:
                self._last_error = str(exc)
                return self._status_locked()

            self._reader_thread = threading.Thread(target=self._consume_output, args=(proc,), daemon=True)
            self._reader_thread.start()
            if self._watchdog_thread is None or not self._watchdog_thread.is_alive():
                self._watchdog_thread = threading.Thread(target=self._watchdog_loop, daemon=True)
                self._watchdog_thread.start()

        deadline = time.time() + wait_seconds
        while time.time() < deadline:
            with self._lock:
                if self._public_url:
                    break
                if self._process and self._process.poll() is not None:
                    tail = " | ".join(self._recent_logs)
                    self._last_error = f"cloudflared exited ({self._process.returncode}): {tail}" if tail else f"cloudflared exited with code {self._process.returncode}"
                    break
            time.sleep(0.25)

        with self._lock:
            if not self._public_url and not self._last_error:
                self._last_error = "Timed out waiting for trycloudflare.com URL."
            return self._status_locked()

    def _consume_output(self, proc: subprocess.Popen[str]) -> None:
        if proc.stdout is None:
            return
        for line in proc.stdout:
            if self._stop_event.is_set():
                break
            cleaned = line.strip()
            match = TRYCLOUDFLARE_RE.search(cleaned)
            with self._lock:
                if cleaned:
                    self._recent_logs.append(cleaned[:180])
                if match and self._process is proc:
                    self._public_url = match.group(0)

    def check_health(self) -> bool:
        """Verify tunnel URL responds on /health."""
        with self._lock:
            url = self._public_url
            self._last_checked_at = time.time()
        if not url:
            return False
        try:
            resp = httpx.get(f"{url}/health", timeout=5.0)
            return resp.status_code == 200
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
            return False

    def reconnect_if_needed(self) -> TunnelStatus:
        """Restart tunnel if process terminated or failed health check unexpectedly."""
        with self._lock:
            dead = self._process is None or self._process.poll() is not None
        if dead or not self.check_health():
            return self.start()
        return self.status()

    def _watchdog_loop(self) -> None:
        """Auto-reconnect cloudflared if it exits or stops responding while active."""
        while not self._stop_event.wait(20.0):
            if self._wanted_running:
                with self._lock:
                    dead = self._process is None or self._process.poll() is not None
                if dead:
                    self.start()

    def stop(self) -> None:
        self._wanted_running = False
        with self._lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        self._stop_event.set()
        if self._process and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
        self._process = None
        self._public_url = None

    def _status_locked(self) -> TunnelStatus:
        permitted, policy_note = evaluate_tunnel_policy(self.env_name)
        running = bool(self._process and self._process.poll() is None and self._public_url)
        return TunnelStatus(
            enabled=running,
            permitted=permitted,
            online=running,
            public_url=self._public_url,
            provider="cloudflared",
            policy_note=policy_note,
            last_checked_at=self._last_checked_at,
            last_error=self._last_error,
        )

    def status(self) -> TunnelStatus:
        with self._lock:
            return self._status_locked()
