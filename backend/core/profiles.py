"""Configurable local AI model profiles and language-compatibility rules."""

from __future__ import annotations

from dataclasses import dataclass

SUPPORTED_STT_LANGUAGES = frozenset({
    "en",
    "es",
    "fr",
    "de",
    "it",
    "pt",
    "hi",
    "ja",
    "ko",
    "zh",
})

ENGLISH_ONLY_STT_MODELS = frozenset({
    "tiny.en",
    "base.en",
    "small.en",
    "medium.en",
})

SUPPORTED_TTS_RUNTIMES = frozenset({"onnx", "pytorch"})

# Kokoro-82M supports English plus select non-Hindi languages; Hindi is STT-only unless a Hindi TTS model is added.
KOKORO_TTS_SUPPORTED_LANGUAGES = ("en", "es", "fr", "it", "ja", "pt", "zh")


@dataclass(frozen=True)
class ModelProfileSpec:
    """Named profile bundling validated STT, LLM, and TTS runtime parameters."""

    id: str
    display_name: str
    description: str
    stt_model: str
    stt_beam_size: int
    llm_model: str
    tts_model: str
    tts_runtime: str
    multilingual_stt_supported: bool
    stt_supported_languages: tuple[str, ...]
    tts_supported_languages: tuple[str, ...]
    tts_hindi_supported: bool
    notes: str


MODEL_PROFILES: dict[str, ModelProfileSpec] = {
    "fast": ModelProfileSpec(
        id="fast",
        display_name="Fast (Default)",
        description="Lowest latency & memory footprint for English voice conversations.",
        stt_model="base.en",
        stt_beam_size=1,
        llm_model="qwen3:1.7b",
        tts_model="hexgrad/Kokoro-82M",
        tts_runtime="onnx",
        multilingual_stt_supported=False,
        stt_supported_languages=("en",),
        tts_supported_languages=("en",),
        tts_hindi_supported=False,
        notes="English-only STT (Whisper Base.en, beam=1), Qwen3 1.7B (think=false), Kokoro ONNX (CPUExecutionProvider).",
    ),
    "balanced": ModelProfileSpec(
        id="balanced",
        display_name="Balanced",
        description="Fast English STT with the PyTorch Kokoro TTS runtime fallback.",
        stt_model="base.en",
        stt_beam_size=1,
        llm_model="qwen3:1.7b",
        tts_model="hexgrad/Kokoro-82M",
        tts_runtime="pytorch",
        multilingual_stt_supported=False,
        stt_supported_languages=("en",),
        tts_supported_languages=("en",),
        tts_hindi_supported=False,
        notes="English-only STT (Whisper Base.en, beam=1), Qwen3 1.7B, Kokoro PyTorch fallback.",
    ),
    "high_accuracy": ModelProfileSpec(
        id="high_accuracy",
        display_name="High Accuracy",
        description="Multilingual Whisper Small (beam=3) with Qwen3 1.7B and Kokoro ONNX.",
        stt_model="small",
        stt_beam_size=3,
        llm_model="qwen3:1.7b",
        tts_model="hexgrad/Kokoro-82M",
        tts_runtime="onnx",
        multilingual_stt_supported=True,
        stt_supported_languages=tuple(sorted(SUPPORTED_STT_LANGUAGES)),
        tts_supported_languages=KOKORO_TTS_SUPPORTED_LANGUAGES,
        tts_hindi_supported=False,
        notes=(
            "Multilingual STT via Whisper Small (beam=3). Kokoro-82M supports English/select languages "
            "and does not provide complete Hindi voice synthesis."
        ),
    ),
}


def base_language_code(language: str | None) -> str:
    """Extract normalized primary ISO language code (e.g., 'en-US' -> 'en')."""
    if not language or not language.strip():
        return "en"
    return language.strip().lower().replace("_", "-").split("-", 1)[0]


def validate_stt_language_compatibility(stt_model: str, language: str | None) -> None:
    """Reject English-only Whisper models when configured for non-English languages."""
    lang_code = base_language_code(language)
    if stt_model in ENGLISH_ONLY_STT_MODELS and lang_code != "en":
        raise ValueError(
            f"English-only STT model '{stt_model}' cannot be used for language '{language}'. "
            "Select multilingual STT model 'small' or the 'high_accuracy' profile."
        )


def resolve_profile_spec(profile_id: str) -> ModelProfileSpec:
    """Return validated preset profile or raise ValueError."""
    normalized = profile_id.strip().lower()
    if normalized not in MODEL_PROFILES:
        valid = ", ".join(MODEL_PROFILES.keys())
        raise ValueError(
            f"Unsupported model_profile '{profile_id}'. Expected one of: {valid}."
        )
    return MODEL_PROFILES[normalized]


def infer_model_profile(
    *,
    stt_model: str,
    stt_beam_size: int,
    llm_model: str,
    tts_model: str,
    tts_runtime: str,
) -> str:
    """Return matching named profile ID, or 'custom' when parameters deviate."""
    for spec in MODEL_PROFILES.values():
        if (
            stt_model == spec.stt_model
            and stt_beam_size == spec.stt_beam_size
            and llm_model == spec.llm_model
            and tts_model == spec.tts_model
            and tts_runtime == spec.tts_runtime
        ):
            return spec.id
    return "custom"
