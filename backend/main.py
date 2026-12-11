"""FastAPI application entry point for the Voice AI Platform."""

from contextlib import asynccontextmanager
import logging

from fastapi import Depends, FastAPI, status

from backend.core.config import Settings, get_settings
from backend.routes.agents import router as agents_router
from backend.routes.chat import router as chat_router
from backend.routes.health import router as health_router
from backend.routes.models import router as models_router
from backend.routes.stt import router as stt_router
from backend.routes.tts import router as tts_router
from backend.routes.voice import router as voice_router
from backend.schemas import RootResponse
from backend.services.model_manager import ModelManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("voice_ai_platform")


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Manage application-scoped ModelManager lifecycle without blocking startup."""
    settings = get_settings()
    manager = ModelManager(settings)
    application.state.model_manager = manager

    if settings.PRELOAD_MODELS_ON_STARTUP:
        manager.preload_startup_models()

    try:
        yield
    finally:
        manager.shutdown()


def create_app() -> FastAPI:
    """Create and configure the FastAPI modular monolith application."""
    settings = get_settings()

    application = FastAPI(
        title=settings.APP_NAME,
        description=(
            "Self-hosted, local-first Voice AI Platform backend."
        ),
        version=settings.APP_VERSION,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    @application.get(
        "/",
        response_model=RootResponse,
        status_code=status.HTTP_200_OK,
        tags=["Root"],
        summary="Service overview",
    )
    def root(
        current_settings: Settings = Depends(get_settings),
    ) -> RootResponse:
        """Return basic service metadata and documentation URL."""
        return RootResponse(
            name=current_settings.APP_NAME,
            version=current_settings.APP_VERSION,
            status="running",
            documentation="/docs",
        )

    application.include_router(health_router, prefix=settings.API_PREFIX)
    application.include_router(models_router, prefix=settings.API_PREFIX)
    application.include_router(agents_router, prefix=settings.API_PREFIX)
    application.include_router(stt_router, prefix=settings.API_PREFIX)
    application.include_router(tts_router, prefix=settings.API_PREFIX)
    application.include_router(chat_router, prefix=settings.API_PREFIX)
    application.include_router(voice_router, prefix=settings.API_PREFIX)

    logger.info(
        "Initialized %s v%s (API prefix: %s)",
        settings.APP_NAME,
        settings.APP_VERSION,
        settings.API_PREFIX,
    )

    return application


app = create_app()
