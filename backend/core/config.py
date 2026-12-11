"""Centralized application settings loaded from environment variables and .env."""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration for the self-hosted Voice AI Platform."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    APP_NAME: str = "Voice AI Platform"
    APP_VERSION: str = "0.1.0"
    API_PREFIX: str = "/api/v1"
    APP_HOST: str = "127.0.0.1"
    APP_PORT: int = 8000

    # LLM (Ollama)
    OLLAMA_URL: str = "http://127.0.0.1:11434"
    LLM_MODEL: str = "qwen3:1.7b"
    LLM_CONTEXT_SIZE: int = 2048

    # STT (Faster Whisper)
    STT_MODEL: str = "small"
    STT_DEVICE: str = "cpu"
    STT_COMPUTE_TYPE: str = "int8"
    STT_CPU_THREADS: int = 4

    # TTS (Kokoro)
    TTS_MODEL: str = "hexgrad/Kokoro-82M"
    TTS_VOICE: str = "af_heart"
    TTS_DEVICE: str = "cpu"
    TTS_SAMPLE_RATE: int = 24000

    # Audio & VAD (Silero VAD)
    AUDIO_SAMPLE_RATE: int = 16000
    VAD_THRESHOLD: float = 0.5
    VAD_SILENCE_MS: int = 600

    # Model lifecycle, limits & concurrency (Phase 4.4)
    PRELOAD_MODELS_ON_STARTUP: bool = False
    WARMUP_MODELS_ON_LOAD: bool = False
    PYTORCH_CPU_THREADS: int = 4
    MAX_UPLOAD_AUDIO_BYTES: int = 10 * 1024 * 1024
    MAX_AUDIO_DURATION_SECONDS: float = 30.0
    MAX_CONCURRENT_INFERENCE: int = 1
    INFERENCE_ACQUIRE_TIMEOUT_SECONDS: float = 0.1
    LLM_REQUEST_TIMEOUT_SECONDS: float = 60.0
    STT_TIMEOUT_SECONDS: float = 60.0
    TTS_TIMEOUT_SECONDS: float = 60.0
    OLLAMA_HEALTH_TIMEOUT_SECONDS: float = 2.0

    # Database
    DATABASE_URL: str = "sqlite:///./voiceai.db"


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
