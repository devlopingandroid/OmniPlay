
from engine.text_buffer import SentenceBuffer


buffer = SentenceBuffer(
    min_chars=10,
    max_chars=120
)

tokens = [
    "Hello",
    ", Yash",
    ".",
    " How",
    " can",
    " I",
    " assist",
    " you",
    " today",
    "?",
    " I am",
    " your AI",
    " assistant"
]

for token in tokens:

    print("Received:", repr(token))

    sentences = buffer.add(token)

    for sentence in sentences:

        print("READY FOR TTS:", sentence)

print("\nFlushing remaining text...")

for sentence in buffer.flush():

    print("READY FOR TTS:", sentence)
