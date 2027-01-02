"""Tasks 4, 5 & 6: Continuous VRAM/RAM/Temp/Power monitor, progressive fit test & Configs A-G."""

from __future__ import annotations

import gc
from pathlib import Path
import tempfile
import threading
import time
from typing import Any

import httpx
import numpy as np
import psutil

from experiments.phase510.model_registry import unload_ollama_model
from experiments.phase510.resource_monitor import compute_distribution_stats, query_ollama_ps


def sample_gpu_detailed() -> dict[str, Any]:
    """Query dedicated VRAM, GPU util%, temperature C, and power draw W via nvidia-smi."""
    import subprocess

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "gpu_name": parts[0],
            "driver_version": parts[1],
            "vram_total_mib": int(parts[2]),
            "vram_used_mib": int(parts[3]),
            "vram_free_mib": int(parts[4]),
            "gpu_util_pct": int(parts[5]),
            "gpu_temp_c": float(parts[6]),
            "power_draw_w": float(parts[7]) if parts[7] not in ("[N/A]", "N/A", "") else None,
        }
    except Exception as exc:
        return {"error": str(exc)}


class ResourceSampler:
    """Background continuous monitor capturing transient VRAM, RAM, CPU, temp, and Ollama offload peaks."""

    def __init__(
        self,
        *,
        interval_s: float = 0.25,
        base_url: str = "http://127.0.0.1:11434",
    ) -> None:
        self.interval_s = max(0.1, float(interval_s))
        self.base_url = base_url
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict[str, Any]] = []
        self._proc = psutil.Process()

    def _loop(self) -> None:
        psutil.cpu_percent(interval=None)
        while not self._stop.is_set():
            vm = psutil.virtual_memory()
            gpu = sample_gpu_detailed()
            ps = query_ollama_ps(self.base_url)
            self.samples.append({
                "t": round(time.monotonic(), 3),
                "vram_used_mib": gpu.get("vram_used_mib"),
                "vram_free_mib": gpu.get("vram_free_mib"),
                "gpu_util_pct": gpu.get("gpu_util_pct"),
                "gpu_temp_c": gpu.get("gpu_temp_c"),
                "power_draw_w": gpu.get("power_draw_w"),
                "ram_avail_gb": round(vm.available / (1024**3), 2),
                "ram_used_gb": round((vm.total - vm.available) / (1024**3), 2),
                "proc_rss_mb": round(self._proc.memory_info().rss / (1024 * 1024), 1),
                "cpu_pct": psutil.cpu_percent(interval=None),
                "ollama_ps": ps,
            })
            self._stop.wait(self.interval_s)

    def __enter__(self) -> ResourceSampler:
        self.samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="ext-hw-sampler")
        self._thread.start()
        return self

    def __exit__(self, *_args: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def summarize(self, target_model: str | None = None) -> dict[str, Any]:
        """Compute exact peak and distribution statistics from collected samples."""
        vrams = [float(s["vram_used_mib"]) for s in self.samples if s.get("vram_used_mib") is not None]
        frees = [float(s["vram_free_mib"]) for s in self.samples if s.get("vram_free_mib") is not None]
        temps = [float(s["gpu_temp_c"]) for s in self.samples if s.get("gpu_temp_c") is not None]
        powers = [float(s["power_draw_w"]) for s in self.samples if s.get("power_draw_w") is not None]
        ram_avails = [float(s["ram_avail_gb"]) for s in self.samples if s.get("ram_avail_gb") is not None]
        rss_vals = [float(s["proc_rss_mb"]) for s in self.samples if s.get("proc_rss_mb") is not None]
        cpus = [float(s["cpu_pct"]) for s in self.samples if s.get("cpu_pct") is not None]
        offloads: list[float] = []
        for s in self.samples:
            for p in s.get("ollama_ps", []):
                if (target_model is None or p.get("name") == target_model) and p.get("gpu_offload_pct") is not None:
                    offloads.append(float(p["gpu_offload_pct"]))

        return {
            "sample_count": len(self.samples),
            "peak_vram_mib": int(max(vrams)) if vrams else None,
            "min_vram_free_mib": int(min(frees)) if frees else None,
            "peak_temp_c": max(temps) if temps else None,
            "peak_power_w": max(powers) if powers else None,
            "min_ram_avail_gb": min(ram_avails) if ram_avails else None,
            "peak_proc_rss_mb": max(rss_vals) if rss_vals else None,
            "cpu_pct_stats": compute_distribution_stats(cpus),
            "gpu_offload_pct_min": min(offloads) if offloads else None,
            "gpu_offload_pct_avg": round(sum(offloads) / len(offloads), 1) if offloads else None,
            "model_count_max": max((len(s.get("ollama_ps", [])) for s in self.samples), default=0),
        }


def _ollama_chat_once(
    model_id: str,
    prompt: str,
    *,
    num_ctx: int = 2048,
    num_predict: int = 64,
    extra_options: dict[str, Any] | None = None,
    base_url: str = "http://127.0.0.1:11434",
    timeout: float = 120.0,
) -> dict[str, Any]:
    opts: dict[str, Any] = {"num_ctx": num_ctx, "num_predict": num_predict, "temperature": 0.0}
    if extra_options:
        opts.update(extra_options)
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "keep_alive": "10m",
        "options": opts,
    }
    t0 = time.perf_counter()
    with httpx.Client(timeout=timeout, trust_env=False) as client:
        r = client.post(f"{base_url.rstrip('/')}/api/chat", json=payload)
        r.raise_for_status()
        data = r.json()
    dt = round(time.perf_counter() - t0, 4)
    eval_cnt = int(data.get("eval_count") or 0)
    eval_dur = float(data.get("eval_duration") or 0) / 1e9
    return {
        "wall_s": dt,
        "load_s": round(float(data.get("load_duration") or 0) / 1e9, 4),
        "tokens": eval_cnt,
        "tps": round(eval_cnt / eval_dur, 2) if eval_dur > 0 else 0.0,
        "reply": str((data.get("message") or {}).get("content") or "").strip()[:160],
        "ps": query_ollama_ps(base_url),
    }


def run_progressive_vram_fit_test(
    model_id: str = "qwen3:4b",
    *,
    num_ctx: int = 2048,
    base_url: str = "http://127.0.0.1:11434",
) -> dict[str, Any]:
    """Task 5: Progressive 12-step coexistence & VRAM residency verification."""
    from engine.stt import STTProvider
    from engine.tts_onnx import ONNXTTSProvider

    unload_ollama_model("qwen3:1.7b", base_url)
    unload_ollama_model("qwen3:4b", base_url)
    time.sleep(1.5)
    gc.collect()

    steps: dict[str, Any] = {}
    stt: STTProvider | None = None
    tts: ONNXTTSProvider | None = None
    wav_dummy = np.zeros(16000, dtype=np.float32)

    try:
        # 1. Idle
        steps["01_idle"] = {"gpu": sample_gpu_detailed(), "ps": query_ollama_ps(base_url)}

        # 2. Qwen3 4B loaded independently
        with ResourceSampler(base_url=base_url) as mon:
            res_llm = _ollama_chat_once(model_id, "Say OK.", num_ctx=num_ctx, num_predict=8, base_url=base_url)
        steps["02_llm_alone"] = {**res_llm, "hw": mon.summarize(model_id)}

        # Unload LLM to test Step 3 Whisper independently
        unload_ollama_model(model_id, base_url)
        time.sleep(1.0)
        with ResourceSampler(base_url=base_url) as mon:
            stt = STTProvider(model_size="base.en", device="auto", compute_type="int8", cpu_threads=4, beam_size=1)
            stt_warm = stt.warmup()
        steps["03_whisper_alone"] = {
            "stt_device": stt.device,
            "stt_compute_type": stt.compute_type,
            "warmup_s": round(stt_warm, 4),
            "hw": mon.summarize(),
        }

        # 4. Both loaded simultaneously (Whisper CUDA + Ollama LLM)
        with ResourceSampler(base_url=base_url) as mon:
            res_co = _ollama_chat_once(model_id, "Reply with the word READY.", num_ctx=num_ctx, num_predict=8, base_url=base_url)
        steps["04_both_loaded"] = {**res_co, "hw": mon.summarize(model_id)}

        # 5. Whisper transcription while LLM remains loaded in VRAM
        with ResourceSampler(base_url=base_url) as mon:
            t0 = time.perf_counter()
            tr_out = stt.transcribe(wav_dummy, language="en")
            t_stt = round(time.perf_counter() - t0, 4)
        steps["05_whisper_transcribe_with_llm_resident"] = {
            "stt_s": t_stt,
            "text": tr_out.get("text", ""),
            "hw": mon.summarize(model_id),
        }

        # 6. LLM generation while Whisper remains loaded
        with ResourceSampler(base_url=base_url) as mon:
            res_gen = _ollama_chat_once(
                model_id,
                "In two short sentences explain how Silero VAD triggers Faster Whisper.",
                num_ctx=num_ctx,
                num_predict=64,
                base_url=base_url,
            )
        steps["06_llm_generate_with_whisper_resident"] = {**res_gen, "hw": mon.summarize(model_id)}

        # 7. Complete STT -> LLM -> Kokoro ONNX pipeline (same memory footprint)
        with ResourceSampler(base_url=base_url) as mon:
            tts = ONNXTTSProvider(intra_op_threads=4)
            tts_warm = tts.warmup()
            t0 = time.perf_counter()
            _ = stt.transcribe(wav_dummy, language="en")
            r7 = _ollama_chat_once(model_id, "Say Northstar Robotics is online.", num_ctx=num_ctx, num_predict=24, base_url=base_url)
            pcm, tts_m = tts.synthesize_pcm(r7["reply"] or "Ready.", voice="af_heart")
            pipe_s = round(time.perf_counter() - t0, 4)
        steps["07_full_stt_llm_tts"] = {
            "tts_warmup_s": round(tts_warm, 4),
            "pipeline_s": pipe_s,
            "tts_proc_s": tts_m.get("processing_time_seconds"),
            "hw": mon.summarize(model_id),
        }

        # 8-11: RAG, Tool, RAG+Tool, Long multi-turn using VoiceEvaluator / isolated agent
        from experiments.phase58_benchmark import _build_isolated_rag_tool_env
        from experiments.phase59_benchmark import _start_northstar_mock, _stop_proc

        proc, mock_url, port = _start_northstar_mock()
        try:
            with tempfile.TemporaryDirectory(prefix="p510ext_fit_", ignore_cleanup_errors=True) as td:
                env = _build_isolated_rag_tool_env(Path(td), northstar_url=mock_url, use_real_vad_stt_tts=False)
                env["settings"].LLM_MODEL = model_id
                env["settings"].LLM_CONTEXT_SIZE = num_ctx
                env["settings"].HTTP_TOOLS_ALLOWED_PORTS = [port]
                env["settings"].HTTP_TOOLS_DEV_ALLOW_LOCAL_HOSTS = ["127.0.0.1", f"127.0.0.1:{port}"]
                try:
                    c, ah = env["client"], env["headers"]
                    # Patch agent LLM cleanly
                    from uuid import UUID
                    from backend.models.agent import Agent

                    with env["sf"]() as db:
                        ag = db.get(Agent, UUID(env["agent_id"]))
                        assert ag is not None
                        ag.llm_model = model_id
                        db.commit()

                    rag_only = c.post(
                        "/api/v1/agents",
                        headers=ah,
                        json={
                            "name": "FitRAG",
                            "system_prompt": "You are Ava.",
                            "llm_model": model_id,
                            "rag_enabled": True,
                            "tools_enabled": False,
                        },
                    ).json()
                    c.post(f"/api/v1/agents/{rag_only['id']}/knowledge-bases", headers=ah, json={"knowledge_base_id": env["kb_id"]})

                    s_rag = c.post("/api/v1/sessions", headers=ah, json={"agent_id": rag_only["id"]}).json()["id"]
                    with ResourceSampler(base_url=base_url) as mon:
                        r8 = c.post(f"/api/v1/sessions/{s_rag}/chat", headers=ah, json={"message": "What is the price of Orion R7?"}).json()
                    steps["08_rag_conversation"] = {"reply": (r8.get("response") or "")[:120], "hw": mon.summarize(model_id)}

                    s_tool = c.post("/api/v1/sessions", headers=ah, json={"agent_id": env["agent_id"]}).json()["id"]
                    with ResourceSampler(base_url=base_url) as mon:
                        r9 = c.post(f"/api/v1/sessions/{s_tool}/chat", headers=ah, json={"message": "Check order NR-1001 status."}).json()
                    steps["09_tool_conversation"] = {
                        "tools": [t["tool_name"] for t in r9.get("tool_executions", [])],
                        "hw": mon.summarize(model_id),
                    }

                    with ResourceSampler(base_url=base_url) as mon:
                        r10 = c.post(f"/api/v1/sessions/{s_tool}/chat", headers=ah, json={"message": "What is the Orion R7 warranty and also convert 5 miles to km?"}).json()
                    steps["10_rag_and_tool"] = {
                        "tools": [t["tool_name"] for t in r10.get("tool_executions", [])],
                        "hw": mon.summarize(model_id),
                    }

                    with ResourceSampler(base_url=base_url) as mon:
                        for idx in range(4):
                            r11 = c.post(f"/api/v1/sessions/{s_tool}/chat", headers=ah, json={"message": f"Quick check {idx+1}: what is the refund window?"}).json()
                    steps["11_long_multi_turn"] = {"reply": (r11.get("response") or "")[:120], "hw": mon.summarize(model_id)}
                finally:
                    env["cleanup"]()
        finally:
            _stop_proc(proc)

        # 12. Overlapping STT + LLM workload concurrently on ThreadPoolExecutor
        import concurrent.futures

        with ResourceSampler(base_url=base_url) as mon:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                f_stt = pool.submit(stt.transcribe, wav_dummy, language="en")
                f_llm = pool.submit(_ollama_chat_once, model_id, "Reply CONCURRENT_OK.", num_ctx=num_ctx, num_predict=12, base_url=base_url)
                stt_ov, llm_ov = f_stt.result(timeout=60), f_llm.result(timeout=60)
        steps["12_overlapping_stt_and_llm"] = {
            "stt_proc_s": stt_ov.get("processing_time_seconds"),
            "llm_wall_s": llm_ov.get("wall_s"),
            "hw": mon.summarize(model_id),
        }

        all_peaks = [s["hw"]["peak_vram_mib"] for s in steps.values() if isinstance(s.get("hw"), dict) and s["hw"].get("peak_vram_mib") is not None]
        all_offloads = [s["hw"]["gpu_offload_pct_min"] for s in steps.values() if isinstance(s.get("hw"), dict) and s["hw"].get("gpu_offload_pct_min") is not None]
        return {
            "model_id": model_id,
            "num_ctx": num_ctx,
            "peak_vram_overall_mib": max(all_peaks) if all_peaks else None,
            "min_gpu_offload_pct": min(all_offloads) if all_offloads else None,
            "steps": steps,
            "oom_error": False,
        }
    except Exception as exc:
        return {"model_id": model_id, "num_ctx": num_ctx, "error": str(exc), "steps": steps, "oom_error": True}
    finally:
        stt = None
        tts = None
        gc.collect()
        unload_ollama_model(model_id, base_url)


def _probe_flash_kv_ephemeral(
    probe_fn: Any,
    *,
    default_base_url: str,
) -> dict[str, Any]:
    """Spin up a temporary isolated Ollama daemon on 11435 with Flash Attention + q8_0 KV cache."""
    import os
    import subprocess

    unload_ollama_model("qwen3:1.7b", default_base_url)
    unload_ollama_model("qwen3:4b", default_base_url)
    time.sleep(1.0)

    env = os.environ.copy()
    env["OLLAMA_HOST"] = "127.0.0.1:11435"
    env["OLLAMA_FLASH_ATTENTION"] = "1"
    env["OLLAMA_KV_CACHE_TYPE"] = "q8_0"
    env["OLLAMA_NUM_PARALLEL"] = "1"
    proc = subprocess.Popen(
        ["ollama", "serve"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    eph_url = "http://127.0.0.1:11435"
    try:
        ready = False
        for _ in range(30):
            try:
                if httpx.get(f"{eph_url}/api/version", timeout=1.0).status_code == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(0.4)
        if not ready:
            return {"label": "Config C2: FlashAttn + q8_0 KV", "status": "FAILED", "error": "Ephemeral ollama serve timeout"}
        return probe_fn(
            "Config C2: Qwen3-4B FlashAttn=1 + KV=q8_0 + num_batch=128 + Whisper CUDA + ctx=2048",
            model_id="qwen3:4b",
            stt_device="cuda",
            stt_compute="int8_float16",
            stt_threads=1,
            num_ctx=2048,
            extra_opts={"num_batch": 128},
            target_base_url=eph_url,
        )
    finally:
        unload_ollama_model("qwen3:4b", eph_url)
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


def run_config_optimization_sweep(
    *,
    base_url: str = "http://127.0.0.1:11434",
) -> dict[str, Any]:
    """Task 6: Evaluate Viability of Configs A, B, C, D, E, F, and G cleanly."""
    from engine.stt import STTProvider
    from engine.tts_onnx import ONNXTTSProvider

    results: dict[str, Any] = {}
    wav_dummy = np.zeros(16000, dtype=np.float32)

    def _probe_config(
        label: str,
        *,
        model_id: str,
        stt_device: str,
        stt_compute: str,
        stt_threads: int,
        num_ctx: int,
        extra_opts: dict[str, Any] | None = None,
        target_base_url: str = base_url,
    ) -> dict[str, Any]:
        unload_ollama_model("qwen3:1.7b", target_base_url)
        unload_ollama_model("qwen3:4b", target_base_url)
        time.sleep(1.0)
        gc.collect()
        stt = None
        tts = None
        try:
            with ResourceSampler(base_url=target_base_url) as mon:
                stt = STTProvider(
                    model_size="base.en",
                    device=stt_device,
                    compute_type=stt_compute,
                    cpu_threads=stt_threads,
                    beam_size=1,
                )
                stt.warmup()
                tts = ONNXTTSProvider(intra_op_threads=4)
                tts.warmup()
                warm = _ollama_chat_once(
                    model_id, "Say OK.", num_ctx=num_ctx, num_predict=8, extra_options=extra_opts, base_url=target_base_url
                )
                lat_llm: list[float] = []
                tps_vals: list[float] = []
                lat_stt: list[float] = []
                for _ in range(3):
                    t_s0 = time.perf_counter()
                    _ = stt.transcribe(wav_dummy, language="en")
                    lat_stt.append(round(time.perf_counter() - t_s0, 4))
                    r = _ollama_chat_once(
                        model_id,
                        "In one short sentence, what does OmniPlay do?",
                        num_ctx=num_ctx,
                        num_predict=40,
                        extra_options=extra_opts,
                        base_url=target_base_url,
                    )
                    lat_llm.append(r["wall_s"])
                    tps_vals.append(r["tps"])
            hw = mon.summarize(model_id)
            return {
                "label": label,
                "status": "OK",
                "model_id": model_id,
                "num_ctx": num_ctx,
                "stt_actual_device": stt.device,
                "stt_actual_compute": stt.compute_type,
                "stt_threads": stt_threads,
                "cold_load_s": warm["load_s"],
                "llm_wall_stats": compute_distribution_stats(lat_llm),
                "tps_stats": compute_distribution_stats(tps_vals),
                "stt_wall_stats": compute_distribution_stats(lat_stt),
                "peak_vram_mib": hw["peak_vram_mib"],
                "min_vram_free_mib": hw["min_vram_free_mib"],
                "min_ram_avail_gb": hw["min_ram_avail_gb"],
                "gpu_offload_pct_min": hw["gpu_offload_pct_min"],
                "gpu_offload_pct_avg": hw["gpu_offload_pct_avg"],
                "ollama_ps_last": warm["ps"],
            }
        except Exception as exc:
            return {"label": label, "status": "FAILED", "error": str(exc)}
        finally:
            stt = None
            tts = None
            gc.collect()

    results["A_qwen3_4b_gpu_whisper_cuda_ctx2048"] = _probe_config(
        "Config A: Qwen3-4B GPU + Whisper CUDA int8_float16 + ctx=2048",
        model_id="qwen3:4b", stt_device="cuda", stt_compute="int8_float16", stt_threads=1, num_ctx=2048,
    )
    results["B_qwen3_4b_gpu_whisper_cuda_ctx1024"] = _probe_config(
        "Config B: Qwen3-4B GPU + Whisper CUDA int8_float16 + ctx=1024",
        model_id="qwen3:4b", stt_device="cuda", stt_compute="int8_float16", stt_threads=1, num_ctx=1024,
    )
    # Config C: test Ollama num_batch=128 AND isolated ephemeral Flash Attention + q8_0 KV cache
    results["C_qwen3_4b_mem_efficient_batch128_ctx2048"] = _probe_config(
        "Config C1: Qwen3-4B num_batch=128 + Whisper CUDA int8_float16 + ctx=2048",
        model_id="qwen3:4b", stt_device="cuda", stt_compute="int8_float16", stt_threads=1, num_ctx=2048,
        extra_opts={"num_batch": 128},
    )
    results["C2_qwen3_4b_flash_attn_kv_q8_0_ctx2048"] = _probe_flash_kv_ephemeral(
        _probe_config, default_base_url=base_url
    )
    # Config D: Whisper on CPU INT8 across threads 2, 4, 6, 8 while Qwen3-4B on GPU
    for th in (2, 4, 6, 8):
        results[f"D_qwen3_4b_gpu_whisper_cpu_t{th}_ctx2048"] = _probe_config(
            f"Config D (threads={th}): Qwen3-4B GPU + Whisper CPU int8 t={th} + ctx=2048",
            model_id="qwen3:4b", stt_device="cpu", stt_compute="int8", stt_threads=th, num_ctx=2048,
        )
    # Config E: Controlled hybrid CPU/GPU layer split (num_gpu probe e.g. 24 layers vs auto)
    results["E_qwen3_4b_hybrid_num_gpu24_whisper_cuda"] = _probe_config(
        "Config E: Qwen3-4B partial GPU (num_gpu=24) + Whisper CUDA + ctx=2048",
        model_id="qwen3:4b", stt_device="cuda", stt_compute="int8_float16", stt_threads=1, num_ctx=2048,
        extra_opts={"num_gpu": 24},
    )
    # Config F: Extended context 4096 (using safest Whisper placement if A spilled)
    a_off = results["A_qwen3_4b_gpu_whisper_cuda_ctx2048"].get("gpu_offload_pct_min") or 0.0
    f_dev = "cuda" if a_off >= 99.0 else "cpu"
    f_comp = "int8_float16" if f_dev == "cuda" else "int8"
    results[f"F_qwen3_4b_ctx4096_whisper_{f_dev}"] = _probe_config(
        f"Config F: Qwen3-4B ctx=4096 + Whisper {f_dev}",
        model_id="qwen3:4b", stt_device=f_dev, stt_compute=f_comp, stt_threads=4 if f_dev == "cpu" else 1, num_ctx=4096,
    )
    # Config G: Existing safe production baseline
    results["G_qwen3_1_7b_safe_baseline_ctx2048"] = _probe_config(
        "Config G: Qwen3-1.7B GPU + Whisper CUDA int8_float16 + ctx=2048",
        model_id="qwen3:1.7b", stt_device="cuda", stt_compute="int8_float16", stt_threads=1, num_ctx=2048,
    )
    return results
