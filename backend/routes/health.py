"""Health liveness and database readiness endpoints."""

import logging

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.core.config import Settings, get_settings
from backend.core.database import get_db
from backend.core.dependencies import Principal, document_authentication, get_current_principal
from backend.schemas import HealthResponse, ModelsHealthResponse, ReadinessResponse
from backend.services.model_manager import ModelManager, get_model_manager

logger = logging.getLogger("voice_ai_platform.health")

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Application liveness check",
)
def health_check(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Return application liveness without assuming AI models are loaded."""
    return HealthResponse(
        status="ok",
        service=settings.APP_NAME,
        version=settings.APP_VERSION,
        models_verified=False,
    )


@router.get(
    "/health/ready",
    response_model=ReadinessResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": ReadinessResponse,
            "description": "Database is unavailable.",
        }
    },
    summary="Application and database readiness check",
    dependencies=[Depends(document_authentication)],
)
def readiness_check(
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ReadinessResponse | JSONResponse:
    """Verify database connectivity and migrated schema without claiming AI models are ready."""
    override_principal = request.app.dependency_overrides.get(get_current_principal)
    if override_principal is not None:
        override_principal()
    else:
        try:
            get_current_principal(request=request, db=db, settings=settings)
        except HTTPException as exc:
            if exc.status_code != status.HTTP_503_SERVICE_UNAVAILABLE:
                raise
            payload = ReadinessResponse(
                status="not_ready",
                service=settings.APP_NAME,
                version=settings.APP_VERSION,
                database="unavailable",
                models_verified=False,
            )
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=payload.model_dump(),
            )

    try:
        db.execute(text("SELECT 1"))
        db.execute(text("SELECT 1 FROM users LIMIT 0"))
    except SQLAlchemyError:
        logger.warning("Database readiness check failed.")
        payload = ReadinessResponse(
            status="not_ready",
            service=settings.APP_NAME,
            version=settings.APP_VERSION,
            database="unavailable",
            models_verified=False,
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload.model_dump(),
        )
    except Exception:
        logger.warning("Unexpected failure during database readiness check.")
        payload = ReadinessResponse(
            status="not_ready",
            service=settings.APP_NAME,
            version=settings.APP_VERSION,
            database="unavailable",
            models_verified=False,
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload.model_dump(),
        )

    return ReadinessResponse(
        status="ready",
        service=settings.APP_NAME,
        version=settings.APP_VERSION,
        database="connected",
        models_verified=False,
    )


@router.get(
    "/health/models",
    response_model=ModelsHealthResponse,
    status_code=status.HTTP_200_OK,
    summary="AI model runtime readiness check",
    description=(
        "Inspect live Ollama connectivity and managed STT/TTS initialization states "
        "without triggering expensive lazy loading."
    ),
)
async def models_health_check(
    request: Request,
    _principal: Principal = Depends(get_current_principal),
    model_manager: ModelManager = Depends(get_model_manager),
) -> ModelsHealthResponse:
    """Return actual AI runtime and model initialization states."""
    ingestion_manager = getattr(request.app.state, "ingestion_manager", None)
    report = await model_manager.get_models_health(ingestion_manager=ingestion_manager)
    return ModelsHealthResponse(**report)
