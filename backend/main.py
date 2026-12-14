"""FastAPI application entry point for the Voice AI Platform."""

import os

# Minimize OpenMP spin-wait contention between PyTorch/Kokoro and CTranslate2/Whisper.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("KMP_BLOCKTIME", "0")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import torch

try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from contextlib import asynccontextmanager
import logging
from pathlib import Path
import time

from fastapi import Depends, FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.core.config import Settings, get_settings
from backend.core.database import engine as default_db_engine
from backend.core.errors import (
    build_error_payload,
    register_exception_handlers,
    request_id_ctx,
    resolve_request_id,
)
from backend.core.metrics import MetricsCollector, configure_structured_logging
from backend.core.rate_limiter import InMemoryRateLimiter, get_request_client_ip
from backend.core.security import validate_auth_settings
from backend.routes.agents import router as agents_router
from backend.routes.api_keys import router as api_keys_router
from backend.routes.auth import router as auth_router
from backend.routes.chat import router as chat_router
from backend.routes.credentials import router as credentials_router
from backend.routes.documents import router as documents_router
from backend.routes.health import router as health_router
from backend.routes.knowledge_bases import router as knowledge_bases_router
from backend.routes.metrics import router as metrics_router
from backend.routes.models import router as models_router
from backend.routes.retrieval import router as retrieval_router
from backend.routes.sessions import router as sessions_router
from backend.routes.stt import router as stt_router
from backend.routes.tool_executions import router as tool_executions_router
from backend.routes.tools import router as tools_router
from backend.routes.tts import router as tts_router
from backend.routes.voice import router as voice_router
from backend.routes.websocket import router as websocket_router
from backend.schemas import RootResponse
from backend.services.ingestion_manager import IngestionManager
from backend.services.knowledge_cache import get_shared_knowledge_cache
from backend.services.model_manager import ModelManager
from backend.services.session_service import SessionLockManager
from backend.services.voice_ticket_service import VoiceTicketManager
from backend.services.websocket_manager import WebSocketManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
configure_structured_logging()
logger = logging.getLogger("voice_ai_platform")


def _classify_rate_limit_bucket(
    path: str,
    method: str,
    settings: Settings,
) -> tuple[str, int] | None:
    """Determine the rate-limit bucket name and per-minute quota for a request."""
    prefix = settings.API_PREFIX.rstrip("/")
    if not path.startswith(prefix):
        return None
    subpath = path[len(prefix) :]
    if subpath == "/health":
        return None
    if method == "POST" and subpath == "/auth/login":
        return ("auth_login", settings.RATE_LIMIT_LOGIN_PER_MINUTE)
    if method == "POST" and subpath == "/auth/register":
        return ("auth_register", settings.RATE_LIMIT_REGISTER_PER_MINUTE)
    if method == "POST" and (
        subpath in {"/stt", "/tts", "/chat", "/chat/stream", "/voice"}
        or subpath.endswith("/chat")
        or subpath.endswith("/chat/stream")
        or subpath.endswith("/voice")
        or subpath.endswith("/documents")
        or subpath.endswith("/process")
    ):
        return ("inference", settings.RATE_LIMIT_INFERENCE_PER_MINUTE)
    return ("rest", settings.RATE_LIMIT_REST_PER_MINUTE)


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Manage application-scoped ModelManager, IngestionManager, locks, rate limiter, and metrics."""
    settings_provider = application.dependency_overrides.get(get_settings, get_settings)
    settings = settings_provider()
    validate_auth_settings(settings)
    manager = ModelManager(settings)
    ingestion_manager = IngestionManager(
        db_bind=default_db_engine,
        settings=settings,
        model_manager=manager,
    )
    ingestion_manager.start()
    ticket_manager = VoiceTicketManager()
    rate_limiter = InMemoryRateLimiter(max_buckets=settings.RATE_LIMIT_MAX_BUCKETS)
    metrics_collector = MetricsCollector()
    application.state.model_manager = manager
    application.state.ingestion_manager = ingestion_manager
    application.state.knowledge_cache = get_shared_knowledge_cache(settings)
    application.state.session_lock_manager = SessionLockManager()
    application.state.ws_manager = WebSocketManager()
    application.state.voice_ticket_manager = ticket_manager
    application.state.rate_limiter = rate_limiter
    application.state.metrics_collector = metrics_collector

    if settings.PRELOAD_MODELS_ON_STARTUP:
        manager.preload_startup_models()

    try:
        yield
    finally:
        active_ing = getattr(application.state, "ingestion_manager", ingestion_manager)
        if active_ing is not None:
            active_ing.shutdown(timeout=5.0)
        rate_limiter.clear()
        ticket_manager.clear()
        manager.shutdown()


def create_app() -> FastAPI:
    """Create and configure the FastAPI modular monolith application."""
    settings = get_settings()
    validate_auth_settings(settings)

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
    application.state.rate_limiter = InMemoryRateLimiter(
        max_buckets=settings.RATE_LIMIT_MAX_BUCKETS
    )
    application.state.metrics_collector = MetricsCollector()

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key", "X-Request-ID"],
    )

    register_exception_handlers(application)

    @application.middleware("http")
    async def observability_and_rate_limit_middleware(request: Request, call_next):
        settings_provider = application.dependency_overrides.get(get_settings, get_settings)
        active_settings = settings_provider()
        rid = resolve_request_id(request.headers.get("X-Request-ID"))
        request.state.request_id = rid
        token = request_id_ctx.set(rid)
        started_at = time.perf_counter()

        limiter: InMemoryRateLimiter | None = getattr(
            application.state, "rate_limiter", None
        )
        metrics: MetricsCollector | None = getattr(
            application.state, "metrics_collector", None
        )

        try:
            if active_settings.RATE_LIMIT_ENABLED and limiter is not None:
                bucket_spec = _classify_rate_limit_bucket(
                    request.url.path,
                    request.method.upper(),
                    active_settings,
                )
                if bucket_spec is not None:
                    bucket_name, limit_val = bucket_spec
                    client_ip = get_request_client_ip(request, active_settings)
                    decision = limiter.check(
                        f"{bucket_name}:{client_ip}",
                        limit=limit_val,
                        window_seconds=60.0,
                    )
                    if not decision.allowed:
                        if metrics is not None:
                            metrics.record_http_request(
                                method=request.method.upper(),
                                route=request.url.path,
                                status_code=429,
                                duration_seconds=time.perf_counter() - started_at,
                            )
                        return JSONResponse(
                            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                            content=build_error_payload(
                                code="rate_limit_exceeded",
                                message="Rate limit exceeded. Please retry later.",
                                request_id=rid,
                            ),
                            headers={
                                "Retry-After": str(decision.retry_after_seconds),
                                "X-Request-ID": rid,
                                "X-Content-Type-Options": "nosniff",
                            },
                        )

            response = await call_next(request)
            elapsed = time.perf_counter() - started_at

            if metrics is not None:
                route_obj = request.scope.get("route")
                route_path = getattr(route_obj, "path", request.url.path)
                metrics.record_http_request(
                    method=request.method.upper(),
                    route=route_path,
                    status_code=response.status_code,
                    duration_seconds=elapsed,
                )

            response.headers["X-Request-ID"] = rid
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["X-Frame-Options"] = "DENY"
            response.headers["Referrer-Policy"] = "no-referrer"
            return response
        finally:
            request_id_ctx.reset(token)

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
    application.include_router(metrics_router, prefix=settings.API_PREFIX)
    application.include_router(auth_router, prefix=settings.API_PREFIX)
    application.include_router(api_keys_router, prefix=settings.API_PREFIX)
    application.include_router(models_router, prefix=settings.API_PREFIX)
    application.include_router(agents_router, prefix=settings.API_PREFIX)
    application.include_router(knowledge_bases_router, prefix=settings.API_PREFIX)
    application.include_router(documents_router, prefix=settings.API_PREFIX)
    application.include_router(retrieval_router, prefix=settings.API_PREFIX)
    application.include_router(credentials_router, prefix=settings.API_PREFIX)
    application.include_router(tools_router, prefix=settings.API_PREFIX)
    application.include_router(tool_executions_router, prefix=settings.API_PREFIX)
    application.include_router(sessions_router, prefix=settings.API_PREFIX)
    application.include_router(stt_router, prefix=settings.API_PREFIX)
    application.include_router(tts_router, prefix=settings.API_PREFIX)
    application.include_router(chat_router, prefix=settings.API_PREFIX)
    application.include_router(voice_router, prefix=settings.API_PREFIX)
    application.include_router(websocket_router)

    playground_dir = Path(__file__).resolve().parent.parent / "frontend" / "playground"
    if playground_dir.is_dir():
        application.mount(
            "/playground/static",
            StaticFiles(directory=str(playground_dir)),
            name="playground-static",
        )

        @application.get(
            "/playground",
            include_in_schema=False,
        )
        def serve_playground() -> FileResponse:
            """Serve the Phase 4.7 browser voice testing playground."""
            return FileResponse(playground_dir / "index.html")

    logger.info(
        "Initialized %s v%s (API prefix: %s)",
        settings.APP_NAME,
        settings.APP_VERSION,
        settings.API_PREFIX,
    )

    return application


app = create_app()
