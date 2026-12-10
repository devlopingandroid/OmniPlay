
import time
import threading
import queue
import sounddevice as sd
import torch

from faster_whisper import WhisperModel

from engine.audio import AudioEngine
from engine.llm import LLMProvider
from engine.tts import TTSProvider
from engine.text_buffer import SentenceBuffer


# ==========================================
# INITIALIZE ENGINE
# ==========================================

def main():

    original_threads = torch.get_num_threads()
    torch.set_num_threads(4)

    audio_engine = AudioEngine(
        silence_ms=600,
        threshold=0.5
    )

    if torch.get_num_threads() != 4:
        torch.set_num_threads(4)

    print(
        f"PyTorch CPU threads: {original_threads} -> "
        f"{torch.get_num_threads()}"
    )

    print("Loading Whisper STT...")

    stt = WhisperModel(
        "small",
        device="cpu",
        compute_type="int8",
        cpu_threads=4
    )

    llm = LLMProvider()

    try:

        tts = TTSProvider(
            voice="af_heart",
            device="cpu"
        )

        llm.warmup()
        tts.warmup()

        print("\n===================================")
        print("STREAMING VOICE AI ASSISTANT READY")
        print("Press Ctrl+C to exit.")
        print("===================================")

        while True:

            audio = audio_engine.record()

            if audio is None:
                continue

            turn_start = time.perf_counter()

            print("[TRANSCRIBING]")

            segments, info = stt.transcribe(
                audio,
                language="en",
                beam_size=3,
                vad_filter=False,
                condition_on_previous_text=False
            )

            user_text = " ".join(
                segment.text.strip()
                for segment in segments
            ).strip()

            stt_latency = (
                time.perf_counter() - turn_start
            )

            if not user_text:
                print("No speech recognized.")
                continue

            print("You:", user_text)

            stream_response(
                user_text,
                llm,
                tts,
                turn_start,
                stt_latency
            )

    except KeyboardInterrupt:

        print("\nAssistant stopped.")

    finally:

        llm.close()
        sd.stop()

        print("Resources released.")


# ==========================================
# STREAMING PIPELINE
# ==========================================

def stream_response(
    user_text,
    llm,
    tts,
    turn_start,
    stt_latency
):

    text_queue = queue.Queue(maxsize=8)
    audio_queue = queue.Queue(maxsize=8)

    stop_event = threading.Event()
    sentinel = object()

    errors = queue.Queue()

    sentence_buffer = SentenceBuffer(
        min_chars=15,
        max_chars=120
    )

    metrics = {
        "first_text": None,
        "first_audio_generated": None,
        "first_playback": None,
        "tts_time": 0.0
    }

    def safe_put(target_queue, item):

        while not stop_event.is_set():

            try:
                target_queue.put(item, timeout=0.1)
                return True

            except queue.Full:
                continue

        return False

    def safe_get(target_queue):

        while not stop_event.is_set():

            try:
                return target_queue.get(timeout=0.1)

            except queue.Empty:
                continue

        return sentinel

    def report_error(exc):

        errors.put(exc)
        stop_event.set()

    # ======================================
    # TTS WORKER
    # ======================================

    def tts_worker():

        try:

            while not stop_event.is_set():

                text = safe_get(text_queue)

                if text is sentinel:
                    break

                start = time.perf_counter()

                for chunk in tts.stream(text):

                    if stop_event.is_set():
                        return

                    if metrics["first_audio_generated"] is None:

                        metrics["first_audio_generated"] = (
                            time.perf_counter() - turn_start
                        )

                    if not safe_put(audio_queue, chunk):
                        return

                metrics["tts_time"] += (
                    time.perf_counter() - start
                )

        except Exception as exc:

            report_error(exc)

        finally:

            safe_put(audio_queue, sentinel)

    # ======================================
    # AUDIO PLAYBACK WORKER
    # ======================================

    def playback_worker():

        try:

            with sd.OutputStream(
                samplerate=tts.sample_rate,
                channels=1,
                dtype="float32"
            ) as output:

                while not stop_event.is_set():

                    audio = safe_get(audio_queue)

                    if audio is sentinel:
                        break

                    if metrics["first_playback"] is None:

                        metrics["first_playback"] = (
                            time.perf_counter() - turn_start
                        )

                        print("\n[SPEAKING]")

                    output.write(
                        audio.reshape(-1, 1)
                    )

        except Exception as exc:

            report_error(exc)

    # ======================================
    # START WORKERS
    # ======================================

    tts_thread = threading.Thread(
        target=tts_worker,
        name="TTSWorker"
    )

    playback_thread = threading.Thread(
        target=playback_worker,
        name="PlaybackWorker"
    )

    tts_thread.start()
    playback_thread.start()

    # ======================================
    # LLM PRODUCER
    # ======================================

    try:

        print("[THINKING]")
        print("Agent: ", end="", flush=True)

        generator = llm.stream(user_text)

        try:

            for token in generator:

                if stop_event.is_set():
                    break

                print(
                    token,
                    end="",
                    flush=True
                )

                sentences = sentence_buffer.add(token)

                for sentence in sentences:

                    if metrics["first_text"] is None:

                        metrics["first_text"] = (
                            time.perf_counter() - turn_start
                        )

                    if not safe_put(text_queue, sentence):
                        break

        finally:

            generator.close()

        for sentence in sentence_buffer.flush():

            if metrics["first_text"] is None:

                metrics["first_text"] = (
                    time.perf_counter() - turn_start
                )

            if not safe_put(text_queue, sentence):
                break

        safe_put(text_queue, sentinel)

        while (
            tts_thread.is_alive()
            or playback_thread.is_alive()
        ):

            tts_thread.join(timeout=0.1)
            playback_thread.join(timeout=0.1)

        if not errors.empty():

            raise errors.get()

    except BaseException:

        stop_event.set()
        raise

    finally:

        stop_event.set()

        tts_thread.join()
        playback_thread.join()

    total_latency = (
        time.perf_counter() - turn_start
    )

    # ======================================
    # PERFORMANCE METRICS
    # ======================================

    print("\n\n--- Streaming Performance ---")

    print(f"STT latency: {stt_latency:.3f}s")

    ttft = llm.metrics.get("ttft")

    if ttft is not None:

        print(f"LLM TTFT: {ttft:.3f}s")

    llm_total = llm.metrics.get("total_latency")

    if llm_total is not None:

        print(f"LLM total: {llm_total:.3f}s")

    if metrics["first_text"] is not None:

        print(
            "First text ready: "
            f"{metrics['first_text']:.3f}s"
        )

    if metrics["first_audio_generated"] is not None:

        print(
            "First audio generated: "
            f"{metrics['first_audio_generated']:.3f}s"
        )

    if metrics["first_playback"] is not None:

        print(
            "First playback: "
            f"{metrics['first_playback']:.3f}s"
        )

    print(
        f"TTS worker time: "
        f"{metrics['tts_time']:.3f}s"
    )

    print(
        f"Complete turn: {total_latency:.3f}s"
    )


if __name__ == "__main__":

    main()
