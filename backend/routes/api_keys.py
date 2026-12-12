"""Developer API key management routes (user JWT required)."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.orm import Session

from backend.core.database import get_db
from backend.core.dependencies import Principal, require_jwt_user
from backend.core.security import parse_scopes_string
from backend.models.api_key import APIKey
from backend.schemas.api_key import (
    APIKeyCreateRequest,
    APIKeyCreateResponse,
    APIKeyListResponse,
    APIKeyResponse,
)
from backend.services.api_key_service import (
    APIKeyNotFoundError,
    APIKeyServiceError,
    APIKeyValidationError,
    create_api_key,
    get_api_key_for_user,
    list_api_keys_for_user,
    revoke_api_key_for_user,
)

router = APIRouter(prefix="/api-keys", tags=["API Keys"])


def _to_response(row: APIKey) -> APIKeyResponse:
    return APIKeyResponse(
        id=row.id,
        name=row.name,
        key_prefix=row.key_prefix,
        scopes=parse_scopes_string(row.scopes),
        is_active=row.is_active,
        created_at=row.created_at,
        last_used_at=row.last_used_at,
        expires_at=row.expires_at,
        revoked_at=row.revoked_at,
    )


@router.post(
    "",
    response_model=APIKeyCreateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a scoped developer API key",
    description=(
        "Generate a high-entropy developer API key (`omni_...`). The full plaintext key "
        "is returned **once only** in this response and never stored or retrievable later. "
        "Requires user JWT authentication."
    ),
)
def create_api_key_endpoint(
    payload: APIKeyCreateRequest,
    principal: Principal = Depends(require_jwt_user),
    db: Session = Depends(get_db),
) -> APIKeyCreateResponse:
    """Create a developer API key owned by the authenticated user."""
    try:
        record, raw_key = create_api_key(
            db,
            user_id=principal.user_id,
            name=payload.name,
            scopes=payload.scopes,
            expires_in_days=payload.expires_in_days,
        )
    except APIKeyValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except APIKeyServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create API key.",
        ) from exc

    return APIKeyCreateResponse(
        id=record.id,
        name=record.name,
        key_prefix=record.key_prefix,
        scopes=parse_scopes_string(record.scopes),
        is_active=record.is_active,
        created_at=record.created_at,
        last_used_at=record.last_used_at,
        expires_at=record.expires_at,
        revoked_at=record.revoked_at,
        api_key=raw_key,
    )


@router.get(
    "",
    response_model=APIKeyListResponse,
    status_code=status.HTTP_200_OK,
    summary="List owned developer API keys",
)
def list_api_keys_endpoint(
    principal: Principal = Depends(require_jwt_user),
    db: Session = Depends(get_db),
) -> APIKeyListResponse:
    """List non-secret API key metadata for the authenticated user."""
    items = list_api_keys_for_user(db, user_id=principal.user_id)
    return APIKeyListResponse(
        items=[_to_response(item) for item in items],
        total=len(items),
    )


@router.get(
    "/{key_id}",
    response_model=APIKeyResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve owned developer API key metadata",
)
def get_api_key_endpoint(
    key_id: UUID,
    principal: Principal = Depends(require_jwt_user),
    db: Session = Depends(get_db),
) -> APIKeyResponse:
    """Retrieve metadata for a single owned API key without exposing secret or digest."""
    try:
        row = get_api_key_for_user(db, user_id=principal.user_id, key_id=key_id)
    except APIKeyNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="API key not found.",
        ) from exc
    return _to_response(row)


@router.delete(
    "/{key_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Revoke an owned developer API key",
)
def revoke_api_key_endpoint(
    key_id: UUID,
    principal: Principal = Depends(require_jwt_user),
    db: Session = Depends(get_db),
) -> Response:
    """Idempotently revoke an owned API key."""
    try:
        revoke_api_key_for_user(db, user_id=principal.user_id, key_id=key_id)
    except APIKeyNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="API key not found.",
        ) from exc
    except APIKeyServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to revoke API key.",
        ) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)
