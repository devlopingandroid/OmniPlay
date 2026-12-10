
from engine.llm import LLMProvider
from engine.text_buffer import SentenceBuffer

import time


llm = LLMProvider()

buffer = SentenceBuffer(
    min_chars=10,
    max_chars=120
)

try:

    llm.warmup()

    while True:

        user_text = input("\nYou: ").strip()

        if user_text.lower() == "exit":
            break

        if not user_text:
            continue

        buffer.reset()

        start = time.perf_counter()

        for token in llm.stream(user_text):

            sentences = buffer.add(token)

            for sentence in sentences:

                elapsed = time.perf_counter() - start

                print(
                    f"[{elapsed:.3f}s] "
                    f"READY FOR TTS: {sentence}"
                )

        for sentence in buffer.flush():

            elapsed = time.perf_counter() - start

            print(
                f"[{elapsed:.3f}s] "
                f"READY FOR TTS: {sentence}"
            )

        print("\nLLM metrics:", llm.metrics)

except KeyboardInterrupt:

    print("\nAssistant stopped.")

finally:

    llm.close()
