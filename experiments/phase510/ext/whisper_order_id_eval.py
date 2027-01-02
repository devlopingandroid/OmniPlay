"""Task 10: Faster Whisper Order-ID & Alphanumeric Accuracy Investigation (isolated)."""

from __future__ import annotations

from pathlib import Path
import re
import time
from typing import Any

import numpy as np
import soundfile as sf

from engine.stt import STTProvider, normalize_vocabulary_hints
from engine.tts_onnx import ONNXTTSProvider
from experiments.phase58_benchmark import _resample_linear
from experiments.phase510.resource_monitor import compute_distribution_stats

ORDER_ID_CASES: list[dict[str, Any]] = [
    {"id": "ord_nr1001", "spoken": "Check order NR-1001 please.", "expected": "NR-1001", "cat": "hyphenated"},
    {"id": "ord_nr1002", "spoken": "Look up order NR-1002 right now.", "expected": "NR-1002", "cat": "hyphenated"},
    {"id": "ord_nr1010", "spoken": "What is the status of order NR-1010?", "expected": "NR-1010", "cat": "hyphenated"},
    {"id": "ord_nr1101", "spoken": "Track order NR-1101 for me.", "expected": "NR-1101", "cat": "hyphenated"},
    {"id": "ord_nr9999", "spoken": "Look up unknown order NR-9999.", "expected": "NR-9999", "cat": "hyphenated"},
    {"id": "ord_digits", "spoken": "My order number is N R dash 1 0 0 1.", "expected": "NR-1001", "cat": "digit_by_digit"},
    {"id": "ord_similar_mr", "spoken": "Verify ticket MR-1001 instead.", "expected": "MR-1001", "cat": "similar"},
    {"id": "ord_alnum", "spoken": "Check part code A7-882 and batch ORD-402B.", "expected": "ORD-402B", "cat": "alphanumeric"},
]

ORDER_AUDIO_CACHE = Path(__file__).resolve().parent / "audio_order_ids"


def _normalize_id_token(hyp: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (hyp or "").lower())


def _id_matched(expected: str, hyp: str, *, normalized: bool = False) -> bool:
    if not hyp:
        return False
    if not normalized:
        return expected.lower() in hyp.lower()
    exp_compact = _normalize_id_token(expected)
    hyp_compact = _normalize_id_token(hyp)
    return bool(exp_compact and exp_compact in hyp_compact)


def _prepare_order_audio_fixtures() -> list[dict[str, Any]]:
    ORDER_AUDIO_CACHE.mkdir(parents=True, exist_ok=True)
    tts = ONNXTTSProvider(intra_op_threads=4)
    tts.warmup()
    rng = np.random.default_rng(510)
    fixtures: list[dict[str, Any]] = []
    for c in ORDER_ID_CASES:
        wav_clean = ORDER_AUDIO_CACHE / f"{c['id']}.wav"
        if not wav_clean.exists():
            pcm24, _ = tts.synthesize_pcm(c["spoken"], voice="af_heart", speed=1.0)
            pcm16 = _resample_linear(pcm24, 24000, 16000)
            sf.write(str(wav_clean), pcm16, 16000, subtype="PCM_16")
        audio_clean, _ = sf.read(str(wav_clean), dtype="float32")
        fixtures.append({**c, "noisy": False, "audio": audio_clean})

        # Also add light background noise variant for NR-1001 / NR-1010 / MR-1001
        if c["id"] in ("ord_nr1001", "ord_nr1010", "ord_similar_mr"):
            wav_noisy = ORDER_AUDIO_CACHE / f"{c['id']}_noisy.wav"
            if not wav_noisy.exists():
                noisy = np.clip(
                    audio_clean + rng.normal(0.0, 0.015, size=audio_clean.shape).astype(np.float32),
                    -1.0,
                    1.0,
                )
                sf.write(str(wav_noisy), noisy, 16000, subtype="PCM_16")
            audio_noisy, _ = sf.read(str(wav_noisy), dtype="float32")
            fixtures.append({
                **c,
                "id": f"{c['id']}_noisy",
                "cat": f"{c['cat']}_noisy",
                "noisy": True,
                "audio": audio_noisy,
            })
    return fixtures


def run_whisper_order_id_benchmark() -> dict[str, Any]:
    """Benchmark Whisper base.en across beam 1/3/5, hotwords, and CUDA vs CPU INT8."""
    fixtures = _prepare_order_audio_fixtures()
    hint_str = normalize_vocabulary_hints(
        "NR-1001, NR-1002, NR-1010, NR-1101, NR-9999, MR-1001, ORD-402B, A7-882, Northstar"
    )

    configs = [
        {"name": "cuda_beam1_no_hints", "device": "cuda", "compute": "int8_float16", "threads": 1, "beam": 1, "hints": None},
        {"name": "cuda_beam3_no_hints", "device": "cuda", "compute": "int8_float16", "threads": 1, "beam": 3, "hints": None},
        {"name": "cuda_beam5_no_hints", "device": "cuda", "compute": "int8_float16", "threads": 1, "beam": 5, "hints": None},
        {"name": "cuda_beam1_with_hints", "device": "cuda", "compute": "int8_float16", "threads": 1, "beam": 1, "hints": hint_str},
        {"name": "cuda_beam3_with_hints", "device": "cuda", "compute": "int8_float16", "threads": 1, "beam": 3, "hints": hint_str},
        {"name": "cpu_t4_beam1_no_hints", "device": "cpu", "compute": "int8", "threads": 4, "beam": 1, "hints": None},
        {"name": "cpu_t4_beam3_with_hints", "device": "cpu", "compute": "int8", "threads": 4, "beam": 3, "hints": hint_str},
    ]

    results: dict[str, Any] = {}
    cached_providers: dict[tuple[str, str, int], STTProvider] = {}
    try:
        for cfg in configs:
            key = (cfg["device"], cfg["compute"], cfg["threads"])
            if key not in cached_providers:
                prov = STTProvider(
                    model_size="base.en",
                    device=cfg["device"],
                    compute_type=cfg["compute"],
                    cpu_threads=cfg["threads"],
                    beam_size=1,
                )
                prov.warmup()
                cached_providers[key] = prov
            prov = cached_providers[key]

            rows: list[dict[str, Any]] = []
            latencies: list[float] = []
            raw_exact = 0
            norm_exact = 0
            for fx in fixtures:
                t0 = time.perf_counter()
                out = prov.transcribe(
                    fx["audio"],
                    language="en",
                    beam_size=cfg["beam"],
                    vocabulary_hints=cfg["hints"],
                )
                dt = round(time.perf_counter() - t0, 4)
                hyp = out.get("text", "")
                ok_raw = _id_matched(fx["expected"], hyp, normalized=False)
                ok_norm = _id_matched(fx["expected"], hyp, normalized=True)
                if ok_raw:
                    raw_exact += 1
                if ok_norm:
                    norm_exact += 1
                latencies.append(dt)
                rows.append({
                    "id": fx["id"],
                    "expected": fx["expected"],
                    "transcript": hyp,
                    "raw_exact": ok_raw,
                    "normalized_exact": ok_norm,
                    "latency_s": dt,
                    "avg_no_speech_prob": out.get("avg_no_speech_prob"),
                })
            n = len(fixtures)
            results[cfg["name"]] = {
                "actual_device": prov.device,
                "actual_compute": prov.compute_type,
                "beam_size": cfg["beam"],
                "used_hints": bool(cfg["hints"]),
                "sample_count": n,
                "raw_exact_matches": raw_exact,
                "raw_exact_rate": round(raw_exact / n, 4),
                "normalized_exact_matches": norm_exact,
                "normalized_exact_rate": round(norm_exact / n, 4),
                "latency_stats": compute_distribution_stats(latencies),
                "rows": rows,
            }
        return {"configs": results}
    finally:
        cached_providers.clear()
