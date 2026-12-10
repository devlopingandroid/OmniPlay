
from engine.llm import LLMProvider


llm = LLMProvider()

try:

    llm.warmup()

    print("\nLLM Provider Ready")

    while True:

        user_text = input("\nYou: ").strip()

        if user_text.lower() == "exit":
            break

        if user_text.lower() == "reset":

            llm.reset_memory()

            print("Conversation memory cleared.")

            continue

        if not user_text:
            continue

        print("Agent: ", end="", flush=True)

        for token in llm.stream(user_text):

            print(
                token,
                end="",
                flush=True
            )

        print("\n\n--- LLM Metrics ---")

        for key, value in llm.metrics.items():

            print(f"{key}: {value}")

except KeyboardInterrupt:

    print("\nStopped.")

finally:

    llm.close()

    print("Resources released.")
