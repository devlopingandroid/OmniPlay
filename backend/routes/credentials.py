"""REST API endpoints for encrypted external credential management (JWT user only)."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from backend.core.config import Settings, get_settings
from backend.core.database import get_db
from backend.core.dependencies import Principal, require_jwt_user
from backend.schemas.tool_credential import (
    ToolCredentialCreate,
    ToolCredentialListResponse,
    ToolCredentialResponse,
    ToolCredentialUpdate,
)
from backend.services.credential_service import (
    CredentialConfigurationError,
    CredentialConflictError,
    CredentialNotFoundError,
    CredentialServiceError,
    create_credential,
    get_credential,
    list_credentials,
    revoke_or_delete_credential,
    update_credential,
)

router = APIRouter(tags=["Credentials"])


@router.post(
    "/credentials",
    response_model=ToolCredentialResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create an encrypted external API credential",
    description=(
        "Encrypts and persists an integration secret using Fernet authenticated encryption "
        "with CREDENTIAL_ENCRYPTION_KEY. Requires user JWT authentication (API keys cannot "
        "administer credentials). Plaintext secrets are never stored or returned afterward."
    ),
)
def create_credential_endpoint(
    payload: ToolCredentialCreate,
    principal: Principal = Depends(require_jwt_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ToolCredentialResponse:
    """Store an encrypted integration credential owned by the authenticated JWT user."""
    try:
        row = create_credential(
            db,
            owner_id=principal.user_id,
            payload=payload,
            settings=settings,
        )
    except CredentialConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except CredentialConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except CredentialServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create credential.",
        ) from exc
    return ToolCredentialResponse.model_validate(row)


@router.get(
    "/credentials",
    response_model=ToolCredentialListResponse,
    status_code=status.HTTP_200_OK,
    summary="List sanitized external credentials for the current user",
)
def list_credentials_endpoint(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    is_active: bool | None = Query(default=None),
    principal: Principal = Depends(require_jwt_user),
    db: Session = Depends(get_db),
) -> ToolCredentialListResponse:
    """List masked credential metadata owned by the authenticated JWT user."""
    items, total = list_credentials(
        db,
        owner_id=principal.user_id,
        limit=limit,
        offset=offset,
        is_active=is_active,
    )
    return ToolCredentialListResponse(
        items=[ToolCredentialResponse.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/credentials/{credential_id}",
    response_model=ToolCredentialResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve sanitized metadata for one credential",
)
def get_credential_endpoint(
    credential_id: UUID,
    principal: Principal = Depends(require_jwt_user),
    db: Session = Depends(get_db),
) -> ToolCredentialResponse:
    """Retrieve one owner-scoped credential without exposing plaintext secrets."""
    try:
        row = get_credential(db, credential_id, owner_id=principal.user_id)
    except CredentialNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Credential not found.",
        ) from exc
    return ToolCredentialResponse.model_validate(row)


@router.patch(
    "/credentials/{credential_id}",
    response_model=ToolCredentialResponse,
    status_code=status.HTTP_200_OK,
    summary="Rotate secret or revoke/reactivate a credential",
)
def update_credential_endpoint(
    credential_id: UUID,
    payload: ToolCredentialUpdate,
    principal: Principal = Depends(require_jwt_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ToolCredentialResponse:
    """Rotate encrypted secret material or revoke an external API credential."""
    try:
        row = update_credential(
            db,
            credential_id,
            payload,
            owner_id=principal.user_id,
            settings=settings,
        )
    except CredentialNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Credential not found.",
        ) from exc
    except CredentialConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except CredentialConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    return ToolCredentialResponse.model_validate(row)


@router.delete(
    "/credentials/{credential_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete an owned credential",
)
def delete_credential_endpoint(
    credential_id: UUID,
    principal: Principal = Depends(require_jwt_user),
    db: Session = Depends(get_db),
) -> Response:
    """Delete an integration credential cleanly, unlinking any tools referencing it."""
    try:
        revoke_or_delete_credential(db, credential_id, owner_id=principal.user_id)
    except CredentialNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Credential not found.",
        ) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)
