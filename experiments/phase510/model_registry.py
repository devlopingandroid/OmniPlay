"""Candidate LLM registry and live Ollama metadata inspection."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import httpx


@dataclass(frozen=True)
class CandidateModelSpec:
    """Declared metadata and capability profile for a candidate local Ollama LLM."""

    model_id: str
    slug: str
    display_name: str
    parameters_label: str
    expected_quantization: str
    estimated_download_gb: float
    native_tools_expected: bool
    supports_think_flag: bool
    default_context_length: int
    license_id: str
    commercial_friendly: bool
    notes: str


CANDIDATE_MODELS: dict[str, CandidateModelSpec] = {
    "qwen3:1.7b": CandidateModelSpec(
        model_id="qwen3:1.7b",
        slug="qwen3_1_7b",
        display_name="Qwen3 1.7B",
        parameters_label="2.0B (Qwen3-1.7B)",
        expected_quantization="Q4_K_M",
        estimated_download_gb=1.4,
        native_tools_expected=True,
        supports_think_flag=True,
        default_context_length=40960,
        license_id="Apache-2.0",
        commercial_friendly=True,
        notes="Current OmniPlay production default; supports native tools and think=false.",
    ),
    "qwen2.5:3b": CandidateModelSpec(
        model_id="qwen2.5:3b",
        slug="qwen2_5_3b",
        display_name="Qwen2.5 3B",
        parameters_label="3.09B",
        expected_quantization="Q4_K_M",
        estimated_download_gb=1.9,
        native_tools_expected=True,
        supports_think_flag=False,
        default_context_length=32768,
        license_id="Qwen Research License Agreement (Non-Commercial)",
        commercial_friendly=False,
        notes="3B Qwen2.5 variant carries Qwen Research non-commercial license.",
    ),
    "qwen3:4b": CandidateModelSpec(
        model_id="qwen3:4b",
        slug="qwen3_4b",
        display_name="Qwen3 4B",
        parameters_label="4.0B",
        expected_quantization="Q4_K_M",
        estimated_download_gb=2.5,
        native_tools_expected=True,
        supports_think_flag=True,
        default_context_length=40960,
        license_id="Apache-2.0",
        commercial_friendly=True,
        notes="Higher-capacity Apache-2.0 model; tight fit alongside CUDA Whisper on 4 GB VRAM.",
    ),
}


def inspect_ollama_runtime(
    base_url: str = "http://127.0.0.1:11434",
    *,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Query live Ollama version, installed tags, and per-candidate `api/show` details."""
    base = base_url.rstrip("/")
    client = httpx.Client(timeout=timeout, trust_env=False)
    try:
        ver_resp = client.get(f"{base}/api/version")
        ollama_version = ver_resp.json().get("version") if ver_resp.status_code == 200 else None

        tags_resp = client.get(f"{base}/api/tags")
        tags_resp.raise_for_status()
        installed_models = {
            m["name"]: m
            for m in tags_resp.json().get("models", [])
            if m.get("name")
        }

        candidates_report: dict[str, dict[str, Any]] = {}
        for mid, spec in CANDIDATE_MODELS.items():
            entry: dict[str, Any] = {
                **asdict(spec),
                "installed": mid in installed_models,
                "status": "READY" if mid in installed_models else "UNAVAILABLE_NOT_INSTALLED",
                "disk_bytes": installed_models[mid].get("size") if mid in installed_models else None,
                "live_details": None,
                "live_capabilities": None,
            }
            if mid in installed_models:
                show_resp = client.post(f"{base}/api/show", json={"model": mid})
                if show_resp.status_code == 200:
                    sdata = show_resp.json()
                    entry["live_details"] = sdata.get("details")
                    entry["live_capabilities"] = sdata.get("capabilities")
            candidates_report[mid] = entry

        return {
            "ollama_version": ollama_version,
            "installed_tags": sorted(installed_models.keys()),
            "candidates": candidates_report,
        }
    finally:
        client.close()


def unload_ollama_model(
    model_id: str,
    base_url: str = "http://127.0.0.1:11434",
) -> None:
    """Explicitly release an Ollama model from VRAM/RAM before switching candidates."""
    client = httpx.Client(timeout=15.0, trust_env=False)
    try:
        client.post(
            f"{base_url.rstrip('/')}/api/chat",
            json={"model": model_id, "messages": [], "keep_alive": 0, "stream": False},
        )
    except Exception:
        pass
    finally:
        client.close()
