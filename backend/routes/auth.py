"""Authentication REST API endpoints (register, login, refresh, logout, profile)."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy.orm import Session

from backend.core.config import Settings, get_settings
from backend.core.database import get_db
from backend.core.dependencies import Principal, require_jwt_user
from backend.models.user import User
from backend.schemas.auth import (
    LogoutResponse,
    RefreshTokenRequest,
    TokenResponse,
    UserLoginRequest,
    UserRegisterRequest,
    UserResponse,
)
from backend.services.auth_service import (
    AuthServiceError,
    AuthValidationError,
    DuplicateEmailError,
    InactiveUserError,
    InvalidCredentialsError,
    RefreshTokenError,
    RegistrationDisabledError,
    authenticate_user,
    issue_token_pair,
    register_user,
    revoke_refresh_token,
    rotate_refresh_token,
)

logger = logging.getLogger("voice_ai_platform.routes.auth")

router = APIRouter(prefix="/auth", tags=["Authentication"])


def _set_refresh_cookie(
    response: Response,
    refresh_token: str,
    settings: Settings,
) -> None:
    response.set_cookie(
        key=settings.REFRESH_COOKIE_NAME,
        value=refresh_token,
        max_age=int(settings.REFRESH_TOKEN_EXPIRE_DAYS) * 86400,
        path=f"{settings.API_PREFIX}/auth",
        httponly=True,
        secure=settings.COOKIE_SECURE,
        samesite=settings.COOKIE_SAMESITE,
    )


def _clear_refresh_cookie(response: Response, settings: Settings) -> None:
    response.delete_cookie(
        key=settings.REFRESH_COOKIE_NAME,
        path=f"{settings.API_PREFIX}/auth",
        httponly=True,
        secure=settings.COOKIE_SECURE,
        samesite=settings.COOKIE_SAMESITE,
    )


def _enforce_cookie_origin_csrf(request: Request, settings: Settings) -> None:
    """Block cross-origin browser requests when cookie credentials are used."""
    origin = request.headers.get("origin")
    if origin and origin not in settings.CORS_ALLOWED_ORIGINS:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cross-origin cookie request rejected.",
        )


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user account",
    description=(
        "Create a new active user account when `PUBLIC_REGISTRATION_ENABLED=true`. "
        "Private self-hosted installations disable public registration by default."
    ),
    responses={
        status.HTTP_403_FORBIDDEN: {"description": "Public registration is disabled."},
        status.HTTP_409_CONFLICT: {"description": "Email address already registered."},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"description": "Invalid email or weak password."},
    },
)
def register_endpoint(
    payload: UserRegisterRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> UserResponse:
    """Register a standard non-admin user account."""
    try:
        user = register_user(
            db,
            email=payload.email,
            display_name=payload.display_name,
            password=payload.password,
            settings=settings,
            is_admin=False,
            enforce_public_flag=True,
        )
    except RegistrationDisabledError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except DuplicateEmailError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except AuthValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except AuthServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to register user account.",
        ) from exc

    return UserResponse.model_validate(user)


@router.post(
    "/login",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticate user and issue JWT + refresh token",
)
def login_endpoint(
    payload: UserLoginRequest,
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> TokenResponse:
    """Verify credentials and issue short-lived JWT plus rotated refresh token."""
    try:
        user = authenticate_user(db, email=payload.email, password=payload.password)
        access_token, expires_in, raw_refresh = issue_token_pair(
            db,
            user=user,
            settings=settings,
        )
    except InvalidCredentialsError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except InactiveUserError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc
    except AuthServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Authentication service failure.",
        ) from exc

    _set_refresh_cookie(response, raw_refresh, settings)
    return TokenResponse(
        access_token=access_token,
        expires_in=expires_in,
        refresh_token=raw_refresh,
        user=UserResponse.model_validate(user),
    )


@router.post(
    "/refresh",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Rotate refresh token and issue a fresh access token",
)
def refresh_endpoint(
    request: Request,
    response: Response,
    payload: RefreshTokenRequest | None = None,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> TokenResponse:
    """Rotate refresh token from request body or HttpOnly cookie with replay detection."""
    cookie_token = request.cookies.get(settings.REFRESH_COOKIE_NAME)
    raw_token = payload.refresh_token if (payload and payload.refresh_token) else None
    if raw_token is None and cookie_token:
        _enforce_cookie_origin_csrf(request, settings)
        raw_token = cookie_token

    if not raw_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token is missing.",
        )

    try:
        user, access_token, expires_in, new_refresh = rotate_refresh_token(
            db,
            raw_refresh_token=raw_token,
            settings=settings,
        )
    except RefreshTokenError as exc:
        _clear_refresh_cookie(response, settings)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
        ) from exc
    except AuthServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to refresh authentication session.",
        ) from exc

    _set_refresh_cookie(response, new_refresh, settings)
    return TokenResponse(
        access_token=access_token,
        expires_in=expires_in,
        refresh_token=new_refresh,
        user=UserResponse.model_validate(user),
    )


@router.post(
    "/logout",
    response_model=LogoutResponse,
    status_code=status.HTTP_200_OK,
    summary="Revoke refresh token session and clear cookie",
)
def logout_endpoint(
    request: Request,
    response: Response,
    payload: RefreshTokenRequest | None = None,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> LogoutResponse:
    """Revoke the active refresh token family and clear browser refresh cookie."""
    cookie_token = request.cookies.get(settings.REFRESH_COOKIE_NAME)
    raw_token = payload.refresh_token if (payload and payload.refresh_token) else None
    if raw_token is None and cookie_token:
        _enforce_cookie_origin_csrf(request, settings)
        raw_token = cookie_token

    try:
        revoke_refresh_token(db, raw_refresh_token=raw_token)
    except AuthServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to revoke authentication session.",
        ) from exc

    _clear_refresh_cookie(response, settings)
    return LogoutResponse(status="logged_out")


@router.get(
    "/me",
    response_model=UserResponse,
    status_code=status.HTTP_200_OK,
    summary="Get authenticated user profile",
)
def me_endpoint(
    principal: Principal = Depends(require_jwt_user),
    db: Session = Depends(get_db),
) -> UserResponse:
    """Return profile metadata for the authenticated JWT user."""
    user = db.get(User, principal.user_id)
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authenticated user is unavailable.",
        )
    return UserResponse.model_validate(user)
