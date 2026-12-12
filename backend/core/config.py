"""Centralized application settings loaded from environment variables and .env."""

from functools import lru_cache
from typing import Literal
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
    DEBUG: bool = False

    # Authentication & Security (Phase 4.8)
    JWT_SECRET_KEY: str = ""
    JWT_ALGORITHM: str = "HS256"
    JWT_ISSUER: str = "voice-ai-platform"
    JWT_AUDIENCE: str = "voice-ai-platform-api"
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = 15
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7
    VOICE_TICKET_EXPIRE_SECONDS: int = 60
    PUBLIC_REGISTRATION_ENABLED: bool = False
    COOKIE_SECURE: bool = True
    COOKIE_SAMESITE: Literal["lax", "strict", "none"] = "lax"
    REFRESH_COOKIE_NAME: str = "omniplay_refresh_token"
    CORS_ALLOWED_ORIGINS: list[str] = [
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    ]
    TRUST_PROXY_HEADERS: bool = False

    # Rate Limiting (Phase 4.9)
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_LOGIN_PER_MINUTE: int = 10
    RATE_LIMIT_REGISTER_PER_MINUTE: int = 5
    RATE_LIMIT_REST_PER_MINUTE: int = 120
    RATE_LIMIT_INFERENCE_PER_MINUTE: int = 30
    RATE_LIMIT_WS_CONNECT_PER_MINUTE: int = 20
    RATE_LIMIT_WS_MAX_CONCURRENT_SESSIONS: int = 4
    RATE_LIMIT_WS_AUDIO_FRAMES_PER_SECOND: int = 80
    RATE_LIMIT_MAX_BUCKETS: int = 10000

    # Model Profile Default (Phase 4 Completion)
    MODEL_PROFILE: Literal["fast", "balanced", "high_accuracy"] = "fast"

    # LLM (Ollama)
    OLLAMA_URL: str = "http://127.0.0.1:11434"
    LLM_MODEL: str = "qwen3:1.7b"
    LLM_CONTEXT_SIZE: int = 2048
    LLM_THINK: bool = False

    # STT (Faster Whisper)
    STT_MODEL: str = "base.en"
    STT_DEVICE: str = "cpu"
    STT_COMPUTE_TYPE: str = "int8"
    STT_CPU_THREADS: int = 4
    STT_BEAM_SIZE: int = 1
    STT_NUM_WORKERS: int = 1
    STT_MAX_VOCABULARY_CHARS: int = 240

    # TTS (Kokoro ONNX default with PyTorch fallback)
    TTS_RUNTIME: Literal["onnx", "pytorch"] = "onnx"
    TTS_MODEL: str = "hexgrad/Kokoro-82M"
    TTS_VOICE: str = "af_heart"
    TTS_DEVICE: str = "cpu"
    TTS_SAMPLE_RATE: int = 24000
    TTS_ONNX_MODEL_PATH: str = "models/kokoro-onnx/kokoro-v1.0.onnx"
    TTS_ONNX_VOICES_PATH: str = "models/kokoro-onnx/voices-v1.0.bin"
    TTS_ONNX_PROVIDER: str = "CPUExecutionProvider"
    TTS_ONNX_INTRA_OP_THREADS: int = 8
    TTS_ONNX_INTER_OP_THREADS: int = 1

    # Audio & VAD (Silero VAD)
    AUDIO_SAMPLE_RATE: int = 16000
    VAD_THRESHOLD: float = 0.5
    VAD_SILENCE_MS: int = 500
    VAD_MIN_SPEECH_MS: int = 128
    VAD_CHUNK_SIZE: int = 512
    VAD_PRE_BUFFER_FRAMES: int = 10
    VAD_MAX_SPEECH_SECONDS: float = 30.0

    # WebSocket real-time streaming (Phase 4.6)
    WS_ALLOWED_ORIGINS: list[str] = [
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    ]
    WS_MAX_INCOMING_FRAME_BYTES: int = 65536
    WS_OUTGOING_AUDIO_QUEUE_SIZE: int = 32
    WS_INACTIVITY_TIMEOUT_SECONDS: float = 120.0
    WS_MAX_CONNECTION_DURATION_SECONDS: float = 1800.0
    WS_PLAYBACK_ACK_TIMEOUT_SECONDS: float = 60.0

    # Model lifecycle, limits & concurrency (Phase 4.4)
    PRELOAD_MODELS_ON_STARTUP: bool = False
    WARMUP_MODELS_ON_LOAD: bool = False
    PYTORCH_CPU_THREADS: int = 8
    PYTORCH_INTEROP_THREADS: int = 1
    MAX_UPLOAD_AUDIO_BYTES: int = 10 * 1024 * 1024
    MAX_AUDIO_DURATION_SECONDS: float = 30.0
    MAX_CONCURRENT_INFERENCE: int = 1
    INFERENCE_ACQUIRE_TIMEOUT_SECONDS: float = 0.1
    LLM_REQUEST_TIMEOUT_SECONDS: float = 60.0
    STT_TIMEOUT_SECONDS: float = 60.0
    TTS_TIMEOUT_SECONDS: float = 60.0
    OLLAMA_HEALTH_TIMEOUT_SECONDS: float = 2.0

    # Conversation context management (Phase 4.5)
    CONTEXT_MAX_HISTORY_TURNS: int = 10
    CONTEXT_CHARS_PER_TOKEN: float = 3.5
    CONTEXT_SAFETY_MARGIN_TOKENS: int = 64

    # Database
    DATABASE_URL: str = "sqlite:///./voiceai.db"


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
