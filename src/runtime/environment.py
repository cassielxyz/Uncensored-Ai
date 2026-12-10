"""Runtime environment detection and hardware diagnostics."""

from __future__ import annotations

import os
import platform
import shutil
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class GpuInfo:
    """Single detected CUDA GPU summary."""

    index: int
    name: str
    total_vram_mb: int
    free_vram_mb: int
    compute_capability: str


@dataclass
class RuntimeDiagnostics:
    """Snapshot of the detected execution environment and hardware."""

    environment: str  # "kaggle", "colab", "local"
    platform_system: str
    platform_release: str
    python_version: str
    pytorch_version: str
    cuda_available: bool
    cuda_version: str
    gpu_count: int
    gpus: List[GpuInfo] = field(default_factory=list)
    total_vram_mb: int = 0
    ram_total_gb: float = 0.0
    ram_available_gb: float = 0.0
    disk_total_gb: float = 0.0
    disk_free_gb: float = 0.0
    working_dir: str = ""
    public_tunnel_policy_allowed: bool = False
    policy_note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def detect_environment() -> str:
    """Detect whether code runs on Kaggle, Google Colab, or local/standard Jupyter."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").exists():
        return "kaggle"
    if (
        os.environ.get("COLAB_RELEASE_TAG")
        or os.environ.get("COLAB_GPU")
        or Path("/content").exists()
    ):
        return "colab"
    return "local"


def _get_memory_gb() -> tuple[float, float]:
    """Read total and available RAM in GiB without requiring psutil."""
    try:
        if os.name == "nt":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return round(stat.ullTotalPhys / (1024**3), 2), round(
                stat.ullAvailPhys / (1024**3), 2
            )

        meminfo = {}
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                key, _, val = line.partition(":")
                meminfo[key.strip()] = int(val.strip().split()[0])
        total_gb = round(meminfo.get("MemTotal", 0) / (1024**2), 2)
        avail_kb = meminfo.get("MemAvailable", meminfo.get("MemFree", 0))
        avail_gb = round(avail_kb / (1024**2), 2)
        return total_gb, avail_gb
    except Exception:
        return 0.0, 0.0


def _detect_gpus() -> tuple[str, bool, str, List[GpuInfo]]:
    """Query PyTorch/CUDA GPU devices safely without failing if torch is absent."""
    try:
        import torch

        pytorch_version = torch.__version__
        cuda_available = bool(torch.cuda.is_available())
        cuda_version = str(getattr(torch.version, "cuda", None) or "none")
        gpus: List[GpuInfo] = []
        if cuda_available:
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                try:
                    free_b, total_b = torch.cuda.mem_get_info(idx)
                    free_mb = int(free_b // (1024**2))
                    total_mb = int(total_b // (1024**2))
                except Exception:
                    total_mb = int(props.total_memory // (1024**2))
                    free_mb = total_mb
                gpus.append(
                    GpuInfo(
                        index=idx,
                        name=props.name,
                        total_vram_mb=total_mb,
                        free_vram_mb=free_mb,
                        compute_capability=f"{props.major}.{props.minor}",
                    )
                )
        return pytorch_version, cuda_available, cuda_version, gpus
    except ImportError:
        return "not-installed", False, "none", []
    except Exception:
        return "error", False, "unknown", []


def evaluate_tunnel_policy(env_name: str) -> tuple[bool, str]:
    """Assess whether temporary external tunneling is explicitly permitted."""
    explicit_opt_in = os.environ.get("CASSIEL_ALLOW_TUNNEL", "").lower() in {"1", "true", "yes"}
    explicit_disable = os.environ.get("CASSIEL_ALLOW_TUNNEL", "").lower() in {"0", "false", "no"}
    is_kaggle_batch = os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "").lower() == "batch"

    if env_name == "kaggle":
        if explicit_disable or (is_kaggle_batch and not explicit_opt_in):
            return (
                False,
                "Kaggle batch commit mode: temporary tunnel skipped so automated run completes cleanly.",
            )
        return (
            True,
            "Kaggle interactive session: temporary Cloudflare Quick Tunnel enabled for personal testing (sessions are ephemeral).",
        )
    if env_name == "colab":
        # Respect Google Colab restrictions: free tier prohibits hosting external web services/proxies.
        colab_paid = os.environ.get("CASSIEL_COLAB_PAID_AUTHORIZED", "").lower() in {"1", "true", "yes"}
        if colab_paid and not explicit_disable:
            return (
                True,
                "Paid Colab plan explicitly authorized by operator; temporary tunnel enabled.",
            )
        return (
            False,
            "Google Colab free tier prohibits external web-service hosting and remote proxies; running in interactive + localhost mode. Use Kaggle Interactive for automatic Quick Tunnel, or set COLAB_PAID_PLAN_AUTHORIZED=True on an authorized paid plan.",
        )
    if explicit_opt_in:
        return True, "Local environment with explicit tunnel opt-in enabled."
    return False, "Local localhost mode active (set CASSIEL_ALLOW_TUNNEL=1 to expose via Quick Tunnel)."


def collect_runtime_diagnostics(working_dir: str | Path | None = None) -> RuntimeDiagnostics:
    """Collect live CPU, RAM, Disk, GPU, and runtime policy diagnostics."""
    env_name = detect_environment()
    target_dir = Path(working_dir) if working_dir else Path.cwd()
    probe_dir = target_dir if target_dir.exists() else Path.cwd()
    disk = shutil.disk_usage(probe_dir)
    ram_total, ram_avail = _get_memory_gb()
    pytorch_version, cuda_available, cuda_version, gpus = _detect_gpus()
    tunnel_allowed, policy_note = evaluate_tunnel_policy(env_name)
    total_vram = sum(g.total_vram_mb for g in gpus)

    return RuntimeDiagnostics(
        environment=env_name,
        platform_system=platform.system(),
        platform_release=platform.release(),
        python_version=sys.version.split()[0],
        pytorch_version=pytorch_version,
        cuda_available=cuda_available,
        cuda_version=cuda_version,
        gpu_count=len(gpus),
        gpus=gpus,
        total_vram_mb=total_vram,
        ram_total_gb=ram_total,
        ram_available_gb=ram_avail,
        disk_total_gb=round(disk.total / (1024**3), 2),
        disk_free_gb=round(disk.free / (1024**3), 2),
        working_dir=str(target_dir),
        public_tunnel_policy_allowed=tunnel_allowed,
        policy_note=policy_note,
    )
