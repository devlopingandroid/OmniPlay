"""Task 12: Kokoro ONNX intra_op/inter_op thread, reuse & SentenceBuffer segmentation benchmark."""

from __future__ import annotations

import time
from typing import Any

import psutil

from engine.text_buffer import SentenceBuffer
from engine.tts_onnx import ONNXTTSProvider
from experiments.phase510.resource_monitor import compute_distribution_stats

TTS_TEXTS: dict[str, str] = {
    "short_reply": "Your order NR-1001 shipped today and arrives in three business days.",
    "medium_reply": (
        "The Orion R7 Robotics Kit costs forty eight thousand five hundred rupees "
        "and includes a twenty four month warranty from delivery."
    ),
    "long_reply": (
        "Hello! The Northstar Robotics Bengaluru Service Center is open Monday through Saturday "
        "from nine thirty AM to six PM. An onsite calibration visit costs one thousand eight hundred rupees, "
        "and firmware version four point two point one fixes encoder drift on dual axis joints."
    ),
}


def run_kokoro_tuning_benchmark(*, repeats: int = 3) -> dict[str, Any]:
    """Evaluate Kokoro ONNX thread settings, warm vs cold, and SentenceBuffer first-chunk limits."""
    b = psutil.sensors_battery()
    power_meta = {
        "ac_plugged": bool(b.power_plugged) if b else None,
        "battery_pct": b.percent if b else None,
    }

    thread_configs = [
        {"intra": 2, "inter": 1},
        {"intra": 4, "inter": 1},
        {"intra": 6, "inter": 1},
        {"intra": 8, "inter": 1},
        {"intra": 4, "inter": 2},
    ]

    thread_results: dict[str, Any] = {}
    for cfg in thread_configs:
        key = f"intra{cfg['intra']}_inter{cfg['inter']}"
        t_init0 = time.perf_counter()
        tts = ONNXTTSProvider(
            intra_op_threads=cfg["intra"],
            inter_op_threads=cfg["inter"],
        )
        init_s = round(time.perf_counter() - t_init0, 4)
        warm_s = round(tts.warmup(), 4)

        by_len: dict[str, Any] = {}
        for tname, txt in TTS_TEXTS.items():
            first_chunks: list[float] = []
            totals: list[float] = []
            rtfs: list[float] = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                fc = None
                audio_dur = 0.0
                for _pcm, meta in tts.stream_pcm(txt, voice="af_heart", speed=1.0):
                    if fc is None:
                        fc = round(time.perf_counter() - t0, 4)
                    audio_dur += float(meta["audio_duration_seconds"])
                tot = round(time.perf_counter() - t0, 4)
                first_chunks.append(fc if fc is not None else tot)
                totals.append(tot)
                if audio_dur > 0:
                    rtfs.append(round(tot / audio_dur, 4))
            by_len[tname] = {
                "first_chunk_s": compute_distribution_stats(first_chunks),
                "total_s": compute_distribution_stats(totals),
                "rtf_stats": compute_distribution_stats(rtfs),
            }
        thread_results[key] = {
            "init_s": init_s,
            "warmup_s": warm_s,
            "by_length": by_len,
        }

    # Streaming segmentation experiment on default intra=4 provider
    tts_ref = ONNXTTSProvider(intra_op_threads=4, inter_op_threads=1)
    tts_ref.warmup()
    seg_configs = {
        "prod_first60_max110": dict(min_chars=6, max_chars=110, first_clause_min_chars=12, first_chunk_max_chars=60),
        "compact_first36_max90": dict(min_chars=6, max_chars=90, first_clause_min_chars=10, first_chunk_max_chars=36),
        "sentence_only_max140": dict(min_chars=12, max_chars=140, first_clause_min_chars=None, first_chunk_max_chars=None),
    }
    seg_results: dict[str, Any] = {}
    sample_stream = TTS_TEXTS["long_reply"]
    for sname, s_kwargs in seg_configs.items():
        sb = SentenceBuffer(**s_kwargs)
        chunks_text: list[str] = []
        # Simulate token-by-token streaming (~5 chars/step)
        for idx in range(0, len(sample_stream), 5):
            chunks_text.extend(sb.add(sample_stream[idx : idx + 5]))
        chunks_text.extend(sb.flush())
        first_seg_s: list[float] = []
        full_seq_s: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fc = None
            for seg in chunks_text:
                for _pcm, _m in tts_ref.stream_pcm(seg, voice="af_heart"):
                    if fc is None:
                        fc = round(time.perf_counter() - t0, 4)
            tot = round(time.perf_counter() - t0, 4)
            first_seg_s.append(fc if fc is not None else tot)
            full_seq_s.append(tot)
        seg_results[sname] = {
            "segment_count": len(chunks_text),
            "first_segment_preview": chunks_text[0] if chunks_text else "",
            "first_chunk_s": compute_distribution_stats(first_seg_s),
            "total_seq_s": compute_distribution_stats(full_seq_s),
        }

    return {
        "power_condition": power_meta,
        "thread_benchmarks": thread_results,
        "segmentation_benchmarks": seg_results,
    }
