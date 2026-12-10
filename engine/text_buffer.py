
import re


class SentenceBuffer:

    def __init__(
        self,
        min_chars=15,
        max_chars=120
    ):

        if not 0 < min_chars <= max_chars:
            raise ValueError("Invalid buffer limits")

        self.buffer = ""
        self.min_chars = min_chars
        self.max_chars = max_chars

    def add(self, text):

        self.buffer += text

        sentences = []

        while self.buffer:

            # Find sentence boundaries followed
            # by whitespace or the end of the buffer
            matches = re.finditer(
                r"[.!?।]+(?=\s|$)",
                self.buffer
            )

            boundary = None

            for match in matches:

                if match.end() >= self.min_chars:

                    boundary = match.end()
                    break

            if (
                boundary is not None
                and boundary <= self.max_chars
            ):

                sentence = self.buffer[:boundary].strip()

                if sentence:
                    sentences.append(sentence)

                self.buffer = self.buffer[boundary:]

                continue

            # Prevent excessively large buffers
            if len(self.buffer) > self.max_chars:

                split_index = self.buffer.rfind(
                    " ",
                    0,
                    self.max_chars + 1
                )

                if split_index <= 0:
                    split_index = self.max_chars

                sentence = self.buffer[:split_index].strip()

                if sentence:
                    sentences.append(sentence)

                self.buffer = self.buffer[split_index:].lstrip()

                continue

            break

        return sentences

    def flush(self):

        remaining = self.buffer.strip()

        self.buffer = ""

        if remaining:
            return [remaining]

        return []

    def reset(self):

        self.buffer = ""
