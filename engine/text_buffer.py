
import re


class SentenceBuffer:

    def __init__(
        self,
        min_chars=15,
        max_chars=120,
        first_clause_min_chars=None,
        first_chunk_max_chars=None,
    ):

        if not 0 < min_chars <= max_chars:
            raise ValueError("Invalid buffer limits")
        if first_clause_min_chars is not None and not 0 < first_clause_min_chars <= max_chars:
            raise ValueError("Invalid first_clause_min_chars limit")
        if first_chunk_max_chars is not None and not 0 < first_chunk_max_chars <= max_chars:
            raise ValueError("Invalid first_chunk_max_chars limit")

        self.buffer = ""
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.first_clause_min_chars = first_clause_min_chars
        self.first_chunk_max_chars = first_chunk_max_chars
        self._emitted_first = False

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

            # Optional early first-clause split to reduce time-to-first-TTS-audio
            if (
                boundary is None
                and not self._emitted_first
                and self.first_clause_min_chars is not None
            ):
                clause_matches = re.finditer(
                    r"[,;:—]+(?=\s)",
                    self.buffer,
                )
                for match in clause_matches:
                    if match.end() >= self.first_clause_min_chars:
                        boundary = match.end()
                        break

            if (
                boundary is not None
                and boundary <= self.max_chars
            ):

                sentence = self.buffer[:boundary].strip()

                if sentence:
                    sentences.append(sentence)
                    self._emitted_first = True

                self.buffer = self.buffer[boundary:]

                continue

            # Early first-chunk cap on word boundary so TTS overlaps LLM without long buffering
            active_limit = (
                self.first_chunk_max_chars
                if not self._emitted_first and self.first_chunk_max_chars is not None
                else self.max_chars
            )
            if len(self.buffer) > active_limit:
                # Avoid splitting inside an unclosed inline math $...$ span if near completion.
                if self.buffer.count("$") % 2 == 1 and len(self.buffer) < self.max_chars + 24:
                    break

                split_index = self.buffer.rfind(
                    " ",
                    0,
                    active_limit + 1
                )

                if split_index <= 0:
                    split_index = active_limit

                # Keep inline math $...$ atomic when possible by splitting just before '$'.
                if self.buffer[:split_index].count("$") % 2 == 1:
                    dollar_idx = self.buffer.rfind("$", 0, split_index)
                    if dollar_idx >= self.min_chars:
                        split_index = dollar_idx

                sentence = self.buffer[:split_index].strip()

                if sentence:
                    sentences.append(sentence)
                    self._emitted_first = True

                self.buffer = self.buffer[split_index:].lstrip()

                continue

            break

        return sentences

    def flush(self):

        remaining = self.buffer.strip()

        self.buffer = ""

        if remaining:
            self._emitted_first = True
            return [remaining]

        return []

    def reset(self):

        self.buffer = ""
        self._emitted_first = False
