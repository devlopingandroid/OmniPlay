"""FastAPI authentication and authorization dependencies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
from uuid import UUID

from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.core.config import Settings, get_settings
from backend.core.database import get_db
from backend.core.security import (
    SUPPORTED_API_SCOPES,
    TokenVerificationError,
    decode_access_token,
)
from backend.models.user import User
from backend.services.api_key_service import authenticate_api_key
from backend.services.voice_ticket_service import VoiceTicketManager


bearer_security = HTTPBearer(
    scheme_name="BearerAuth",
    bearerFormat="JWT",
    description="Paste the access_token from POST /api/v1/auth/login, without the Bearer prefix.",
    auto_error=False,
)
api_key_security = APIKeyHeader(
    name="X-API-Key",
    scheme_name="DeveloperAPIKey",
    description="Developer API key (omni_...). Existing Authorization: ApiKey requests are also supported.",
    auto_error=False,
)


def document_authentication(
    _bearer: HTTPAuthorizationCredentials | None = Security(bearer_security),
    _api_key: str | None = Security(api_key_security),
) -> None:
    """Expose alternative credentials to OpenAPI; the resolver enforces authentication."""


@dataclass(frozen=True)
class Principal:
    """Authenticated caller identity resolved from a JWT token or developer API key."""

    user_id: UUID
    email: str
    display_name: str
    is_admin: bool
    auth_type: Literal["jwt", "api_key"]
    scopes: frozenset[str]
    api_key_id: UUID | None = None


def _unauthorized(detail: str = "Authentication credentials are required or invalid.") -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_current_principal(
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    _security: None = Depends(document_authentication),
) -> Principal:
    """Authenticate the caller via JWT Bearer token or developer API key."""
    return _resolve_principal(request, db, settings)


def _resolve_principal(
    request: Request,
    db: Session,
    settings: Settings,
) -> Principal:
    """Authenticate the caller via JWT Bearer token or developer API key."""
    auth_header = request.headers.get("Authorization")
    x_api_key = request.headers.get("X-API-Key")

    if auth_header:
        parts = auth_header.strip().split(None, 1)
        if len(parts) != 2:
            raise _unauthorized("Malformed Authorization header.")
        scheme, credential = parts[0].lower(), parts[1].strip()
        if not credential:
            raise _unauthorized("Empty authentication credential.")

        if scheme == "bearer":
            try:
                payload = decode_access_token(credential, settings)
            except TokenVerificationError as exc:
                raise _unauthorized(str(exc)) from exc
            try:
                user = db.get(User, UUID(str(payload["sub"])))
            except SQLAlchemyError as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Database service is unavailable.",
                ) from exc
            if user is None or not user.is_active:
                raise _unauthorized("Authenticated user is unavailable or inactive.")
            return Principal(
                user_id=user.id,
                email=user.email,
                display_name=user.display_name,
                is_admin=user.is_admin,
                auth_type="jwt",
                scopes=SUPPORTED_API_SCOPES,
            )

        if scheme == "apikey":
            try:
                auth_result = authenticate_api_key(db, raw_key=credential)
            except SQLAlchemyError as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Database service is unavailable.",
                ) from exc
            if auth_result is None:
                raise _unauthorized("Invalid, expired, or revoked API key.")
            user, api_key, scopes = auth_result
            return Principal(
                user_id=user.id,
                email=user.email,
                display_name=user.display_name,
                is_admin=user.is_admin,
                auth_type="api_key",
                scopes=scopes,
                api_key_id=api_key.id,
            )

        raise _unauthorized("Unsupported Authorization scheme. Use Bearer or ApiKey.")

    if x_api_key:
        try:
            auth_result = authenticate_api_key(db, raw_key=x_api_key)
        except SQLAlchemyError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Database service is unavailable.",
            ) from exc
        if auth_result is None:
            raise _unauthorized("Invalid, expired, or revoked API key.")
        user, api_key, scopes = auth_result
        return Principal(
            user_id=user.id,
            email=user.email,
            display_name=user.display_name,
            is_admin=user.is_admin,
            auth_type="api_key",
            scopes=scopes,
            api_key_id=api_key.id,
        )

    raise _unauthorized("Missing authentication credentials.")


def require_jwt_user(
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    _bearer: HTTPAuthorizationCredentials | None = Security(bearer_security),
) -> Principal:
    """Ensure the caller authenticated with a user JWT access token, not an API key."""
    principal = _resolve_principal(request, db, settings)
    if principal.auth_type != "jwt":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User JWT authentication is required for this endpoint.",
        )
    return principal


def require_scopes(*required_scopes: str):
    """Build a dependency verifying that the caller holds all required scopes."""

    def _checker(principal: Principal = Depends(get_current_principal)) -> Principal:
        if principal.auth_type == "jwt":
            return principal
        missing = [scope for scope in required_scopes if scope not in principal.scopes]
        if missing:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Insufficient API key scopes. Missing: {', '.join(missing)}.",
            )
        return principal

    return _checker


def get_voice_ticket_manager(request: Request) -> VoiceTicketManager:
    """Retrieve the application-scoped single-use voice ticket manager."""
    manager = getattr(request.app.state, "voice_ticket_manager", None)
    if manager is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Voice ticket service is unavailable.",
        )
    return manager
