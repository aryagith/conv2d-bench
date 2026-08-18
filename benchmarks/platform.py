"""Detect a stable platform id for benchmark CSV rows.

No hardcoded machine paths. Safe to import on machines without a GPU:
nvidia-smi failures become empty gpu fields, not exceptions.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from typing import Optional


def _run(cmd: list[str]) -> Optional[str]:
    try:
        proc = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def _nvidia_smi_query(field: str) -> Optional[str]:
    if shutil.which("nvidia-smi") is None:
        return None
    out = _run(["nvidia-smi", "--query-gpu=" + field, "--format=csv,noheader"])
    if not out:
        return None
    # Multi-GPU: first line only (pin benches to GPU 0).
    return out.splitlines()[0].strip()


def _host_kind() -> str:
    if os.environ.get("KAGGLE_URL_BASE"):
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"):
        return "colab"
    return "local"


def _gpu_slug(gpu_name: str) -> Optional[str]:
    n = gpu_name.lower()
    if "t4" in n:
        return "t4"
    if "p100" in n:
        return "p100"
    if "4060" in n:
        return "4060"
    if "4090" in n:
        return "4090"
    return None


def detect_platform() -> dict:
    """Return a dict matching the CSV metadata columns (plus host_kind)."""
    host = _host_kind()
    gpu_name = _nvidia_smi_query("name")
    driver_version = _nvidia_smi_query("driver_version")

    cuda_runtime = None
    if shutil.which("nvcc"):
        nvcc_out = _run(["nvcc", "--version"])
        # Example: "Cuda compilation tools, release 12.2, V12.2.140"
        if nvcc_out and "release" in nvcc_out:
            after = nvcc_out.split("release", 1)[1].strip()
            cuda_runtime = after.split(",")[0].strip().split()[0]

    slug = _gpu_slug(gpu_name) if gpu_name else None
    if host == "kaggle" and slug:
        platform = f"kaggle-{slug}"
    elif host == "colab" and slug:
        platform = f"colab-{slug}"
    elif host == "local" and slug == "4060":
        platform = "laptop-4060"
    elif host == "local" and slug:
        platform = f"local-{slug}"
    elif gpu_name:
        platform = "unknown"
    elif host in ("kaggle", "colab"):
        platform = f"{host}-cpu"
    else:
        platform = "local-cpu"

    return {
        "platform": platform,
        "gpu_name": gpu_name or "",
        "driver_version": driver_version or "",
        "cuda_runtime": cuda_runtime or "",
        "host_kind": host,
    }


if __name__ == "__main__":
    info = detect_platform()
    for key, value in info.items():
        print(f"{key}: {value}")
