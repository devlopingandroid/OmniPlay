"""Model catalogue endpoints exposing configured local AI components."""

from fastapi import APIRouter, Depends, status

from backend.core.config import Settings, get_settings
from backend.schemas import ModelCatalogueEntry, ModelsCatalogueResponse

router = APIRouter(tags=["Models"])


@router.get(
    "/models",
    response_model=ModelsCatalogueResponse,
    status_code=status.HTTP_200_OK,
    summary="List configured local AI models",
)
def list_models(
    settings: Settings = Depends(get_settings),
) -> ModelsCatalogueResponse:
    """Return configured model metadata distinct from live runtime readiness."""
    models = [
        ModelCatalogueEntry(
            component="llm",
            model_id=settings.LLM_MODEL,
            display_name="Qwen3 1.7B",
            provider="Ollama",
            device="ollama-managed",
            local_inference=True,
            availability_verified=False,
            runtime_status="configured_not_loaded",
            config={
                "base_url": settings.OLLAMA_URL,
                "context_size": settings.LLM_CONTEXT_SIZE,
            },
        ),
        ModelCatalogueEntry(
            component="stt",
            model_id=settings.STT_MODEL,
            display_name="Faster Whisper Small",
            provider="Faster Whisper",
            device=settings.STT_DEVICE,
            local_inference=True,
            availability_verified=False,
            runtime_status="configured_not_loaded",
            config={
                "compute_type": settings.STT_COMPUTE_TYPE,
                "cpu_threads": settings.STT_CPU_THREADS,
                "sample_rate": settings.AUDIO_SAMPLE_RATE,
            },
        ),
        ModelCatalogueEntry(
            component="tts",
            model_id=settings.TTS_MODEL,
            display_name="Kokoro 82M",
            provider="Kokoro",
            device=settings.TTS_DEVICE,
            local_inference=True,
            availability_verified=False,
            runtime_status="configured_not_loaded",
            config={
                "voice": settings.TTS_VOICE,
                "sample_rate": settings.TTS_SAMPLE_RATE,
            },
        ),
        ModelCatalogueEntry(
            component="vad",
            model_id="silero-vad",
            display_name="Silero VAD",
            provider="Silero",
            device="cpu",
            local_inference=True,
            availability_verified=False,
            runtime_status="configured_not_loaded",
            config={
                "sample_rate": settings.AUDIO_SAMPLE_RATE,
                "threshold": settings.VAD_THRESHOLD,
                "silence_ms": settings.VAD_SILENCE_MS,
            },
        ),
    ]

    return ModelsCatalogueResponse(
        availability_verified=False,
        note=(
            "Configured model definitions from application settings. "
            "Runtime availability and model loading are not performed here."
        ),
        models=models,
    )
