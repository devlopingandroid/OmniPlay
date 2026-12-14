"""Model catalogue and warm-up endpoints for configured local AI components."""

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from backend.core.config import Settings, get_settings
from backend.core.dependencies import Principal, get_current_principal, require_scopes
from backend.core.profiles import MODEL_PROFILES
from backend.schemas import (
    ModelCatalogueEntry,
    ModelProfileEntry,
    ModelsCatalogueResponse,
    ModelsHealthResponse,
)
from backend.services.model_manager import (
    ModelInitializationError,
    ModelManager,
    get_model_manager,
)

router = APIRouter(tags=["Models"])


@router.get(
    "/models",
    response_model=ModelsCatalogueResponse,
    status_code=status.HTTP_200_OK,
    summary="List configured local AI models and runtime profiles",
)
def list_models(
    _principal: Principal = Depends(get_current_principal),
    settings: Settings = Depends(get_settings),
) -> ModelsCatalogueResponse:
    """Return configured model metadata and selectable profiles distinct from runtime readiness."""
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
                "think": settings.LLM_THINK,
            },
        ),
        ModelCatalogueEntry(
            component="stt",
            model_id=settings.STT_MODEL,
            display_name=f"Faster Whisper ({settings.STT_MODEL})",
            provider="Faster Whisper",
            device=settings.STT_DEVICE,
            local_inference=True,
            availability_verified=False,
            runtime_status="configured_not_loaded",
            config={
                "compute_type": settings.STT_COMPUTE_TYPE,
                "cpu_threads": settings.STT_CPU_THREADS,
                "beam_size": settings.STT_BEAM_SIZE,
                "num_workers": settings.STT_NUM_WORKERS,
                "sample_rate": settings.AUDIO_SAMPLE_RATE,
            },
        ),
        ModelCatalogueEntry(
            component="tts",
            model_id=settings.TTS_MODEL,
            display_name=(
                "Kokoro 82M (ONNX)"
                if settings.TTS_RUNTIME == "onnx"
                else "Kokoro 82M (PyTorch)"
            ),
            provider=(
                "Kokoro ONNX" if settings.TTS_RUNTIME == "onnx" else "Kokoro PyTorch"
            ),
            device=settings.TTS_DEVICE,
            local_inference=True,
            availability_verified=False,
            runtime_status="configured_not_loaded",
            config={
                "runtime": settings.TTS_RUNTIME,
                "execution_provider": settings.TTS_ONNX_PROVIDER,
                "intra_op_threads": settings.TTS_ONNX_INTRA_OP_THREADS,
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
        ModelCatalogueEntry(
            component="embedding",
            model_id=settings.EMBEDDING_MODEL,
            display_name="BGE Small EN v1.5",
            provider="SentenceTransformers",
            device=settings.EMBEDDING_DEVICE,
            local_inference=True,
            availability_verified=False,
            runtime_status="configured_not_loaded",
            config={
                "dimension": 384 if settings.EMBEDDING_MODEL == "BAAI/bge-small-en-v1.5" else None,
                "max_seq_length": settings.EMBEDDING_MAX_SEQ_LENGTH,
                "batch_size": settings.EMBEDDING_BATCH_SIZE,
                "normalize": settings.EMBEDDING_NORMALIZE,
                "multilingual": False,
                "revision": settings.EMBEDDING_MODEL_REVISION or "main",
            },
        ),
    ]

    profiles = [
        ModelProfileEntry(
            id=spec.id,
            display_name=spec.display_name,
            description=spec.description,
            is_default=(spec.id == settings.MODEL_PROFILE),
            stt_model=spec.stt_model,
            stt_beam_size=spec.stt_beam_size,
            llm_model=spec.llm_model,
            tts_model=spec.tts_model,
            tts_runtime=spec.tts_runtime,
            multilingual_stt_supported=spec.multilingual_stt_supported,
            stt_supported_languages=list(spec.stt_supported_languages),
            tts_supported_languages=list(spec.tts_supported_languages),
            tts_hindi_supported=spec.tts_hindi_supported,
            notes=spec.notes,
        )
        for spec in MODEL_PROFILES.values()
    ]

    return ModelsCatalogueResponse(
        availability_verified=False,
        note=(
            "Configured model definitions and profiles from application settings. "
            "Runtime availability and model loading are not performed here."
        ),
        default_profile=settings.MODEL_PROFILE,
        profiles=profiles,
        models=models,
    )


@router.post(
    "/models/warmup",
    response_model=ModelsHealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Preload and warm up local AI models",
    description=(
        "Explicitly initialize and warm up Silero VAD, Faster Whisper STT, "
        "Kokoro TTS, and Ollama LLM once so subsequent voice turns execute warm. "
        "Pass `include_embeddings=true` to also initialize the local CPU embedding model."
    ),
)
async def warmup_models_endpoint(
    request: Request,
    include_embeddings: bool = Query(default=False),
    _principal: Principal = Depends(require_scopes("inference:execute")),
    model_manager: ModelManager = Depends(get_model_manager),
) -> ModelsHealthResponse:
    """Preload and warm up all managed AI models without duplicating instances."""
    ingestion_manager = getattr(request.app.state, "ingestion_manager", None)
    try:
        report = await model_manager.warmup_all_async(
            include_embeddings=include_embeddings,
            ingestion_manager=ingestion_manager,
        )
    except ModelInitializationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    return ModelsHealthResponse(**report)


@router.post(
    "/models/embeddings/warmup",
    response_model=ModelsHealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Initialize and warm up the local embedding engine",
)
async def warmup_embeddings_endpoint(
    request: Request,
    _principal: Principal = Depends(require_scopes("knowledge:write")),
    model_manager: ModelManager = Depends(get_model_manager),
) -> ModelsHealthResponse:
    """Explicitly warm up the local CPU SentenceTransformer embedding provider."""
    import asyncio

    ingestion_manager = getattr(request.app.state, "ingestion_manager", None)
    loop = asyncio.get_running_loop()
    try:
        await loop.run_in_executor(None, model_manager.warmup_embedding)
        report = await model_manager.get_models_health(ingestion_manager=ingestion_manager)
    except ModelInitializationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    return ModelsHealthResponse(**report)
