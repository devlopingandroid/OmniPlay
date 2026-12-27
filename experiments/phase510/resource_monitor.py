"""Hardware, process RSS, GPU VRAM, Ollama offloading, and statistical helpers."""

from __future__ import annotations

import math
import os
import shutil
import statistics
import subprocess
from typing import Any

import httpx
import psutil


def query_nvidia_smi() -> dict[str, Any]:
    """Query local NVIDIA GPU name, memory used/free/total, and utilization safely."""
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        line = res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return {
            "gpu_name": parts[0],
            "vram_total_mib": int(parts[1]),
            "vram_used_mib": int(parts[2]),
            "vram_free_mib": int(parts[3]),
            "gpu_util_pct": int(parts[4]),
        }
    except Exception as exc:
        return {"error": str(exc)}


def query_ollama_ps(base_url: str = "http://127.0.0.1:11434") -> list[dict[str, Any]]:
    """Inspect active loaded Ollama models, VRAM/RAM split, and GPU offloading pct."""
    client = httpx.Client(timeout=3.0, trust_env=False)
    try:
        resp = client.get(f"{base_url.rstrip('/')}/api/ps")
        resp.raise_for_status()
        out = []
        for m in resp.json().get("models", []):
            size = int(m.get("size") or 0)
            size_vram = int(m.get("size_vram") or 0)
            gpu_pct = round((size_vram / size) * 100.0, 1) if size > 0 else 0.0
            out.append({
                "name": m.get("name"),
                "size_mb": round(size / (1024 * 1024), 1),
                "size_vram_mb": round(size_vram / (1024 * 1024), 1),
                "gpu_offload_pct": gpu_pct,
                "context_length": m.get("context_length"),
            })
        return out
    except Exception:
        return []
    finally:
        client.close()


def capture_resource_snapshot(base_url: str = "http://127.0.0.1:11434") -> dict[str, Any]:
    """Capture system RAM, CPU%, process RSS, disk free, battery/AC, GPU VRAM, and Ollama ps."""
    proc = psutil.Process(os.getpid())
    vm = psutil.virtual_memory()
    du = shutil.disk_usage(".")
    bat = psutil.sensors_battery()
    return {
        "process_rss_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
        "system_cpu_pct": psutil.cpu_percent(interval=0.05),
        "system_ram_total_gb": round(vm.total / (1024**3), 2),
        "system_ram_available_gb": round(vm.available / (1024**3), 2),
        "disk_free_gb": round(du.free / (1024**3), 2),
        "battery_pct": bat.percent if bat else None,
        "ac_plugged": bool(bat.power_plugged) if bat else None,
        "gpu": query_nvidia_smi(),
        "ollama_ps": query_ollama_ps(base_url),
    }


def compute_distribution_stats(values: list[float]) -> dict[str, float | int | None]:
    """Return sample size, min, max, mean, median, P95, and stdev cleanly."""
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n = len(clean)
    if n == 0:
        return {
            "n": 0,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "p95": None,
            "stdev": None,
        }
    s = sorted(clean)
    p95_idx = min(n - 1, max(0, int(math.ceil(0.95 * n)) - 1))
    return {
        "n": n,
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
        "mean": round(statistics.mean(s), 4),
        "median": round(statistics.median(s), 4),
        "p95": round(s[p95_idx], 4),
        "stdev": round(statistics.stdev(s), 4) if n >= 2 else 0.0,
    }
