"""Developer API key creation, listing, revocation, and verification service."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.core.security import (
    SUPPORTED_API_SCOPES,
    constant_time_equals,
    generate_api_key,
    hash_secret_token,
    parse_scopes_string,
)
from backend.models.api_key import APIKey
from backend.models.user import User

_LAST_USED_UPDATE_INTERVAL_SECONDS = 300


class APIKeyServiceError(Exception):
    """Base exception for API key management errors."""


class APIKeyNotFoundError(APIKeyServiceError):
    """Raised when an API key does not exist for the authenticated owner."""


class APIKeyValidationError(APIKeyServiceError):
    """Raised when API key inputs or scopes are invalid."""


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def create_api_key(
    db: Session,
    *,
    user_id: UUID,
    name: str,
    scopes: list[str],
    expires_in_days: int | None = None,
) -> tuple[APIKey, str]:
    """Create a scoped API key and return (APIKey row, plaintext secret once)."""
    cleaned_name = (name or "").strip()
    if not cleaned_name:
        raise APIKeyValidationError("API key name must not be empty.")

    valid_scopes = parse_scopes_string(",".join(scopes))
    if not valid_scopes or len(valid_scopes) != len(set(s.strip() for s in scopes)):
        raise APIKeyValidationError(
            f"All scopes must be valid: {', '.join(sorted(SUPPORTED_API_SCOPES))}."
        )

    raw_key, key_prefix, key_digest = generate_api_key()
    expires_at: datetime | None = None
    if expires_in_days is not None:
        expires_at = datetime.now(UTC) + timedelta(days=int(expires_in_days))

    record = APIKey(
        user_id=user_id,
        name=cleaned_name,
        key_prefix=key_prefix,
        key_digest=key_digest,
        scopes=",".join(valid_scopes),
        is_active=True,
        expires_at=expires_at,
    )
    try:
        db.add(record)
        db.commit()
        db.refresh(record)
        return record, raw_key
    except SQLAlchemyError as exc:
        db.rollback()
        raise APIKeyServiceError("Failed to create API key.") from exc


def list_api_keys_for_user(db: Session, *, user_id: UUID) -> list[APIKey]:
    """List all API keys owned by the given user ordered newest first."""
    stmt = (
        select(APIKey)
        .where(APIKey.user_id == user_id)
        .order_by(APIKey.created_at.desc(), APIKey.id.desc())
    )
    return list(db.scalars(stmt).all())


def get_api_key_for_user(db: Session, *, user_id: UUID, key_id: UUID) -> APIKey:
    """Retrieve a single API key owned by the given user."""
    row = db.scalar(
        select(APIKey).where(APIKey.id == key_id, APIKey.user_id == user_id)
    )
    if row is None:
        raise APIKeyNotFoundError("API key not found.")
    return row


def revoke_api_key_for_user(db: Session, *, user_id: UUID, key_id: UUID) -> None:
    """Idempotently revoke an owned API key."""
    row = get_api_key_for_user(db, user_id=user_id, key_id=key_id)
    if not row.is_active and row.revoked_at is not None:
        return

    now = datetime.now(UTC)
    row.is_active = False
    if row.revoked_at is None:
        row.revoked_at = now
    try:
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise APIKeyServiceError("Failed to revoke API key.") from exc


def authenticate_api_key(
    db: Session, *, raw_key: str
) -> tuple[User, APIKey, frozenset[str]] | None:
    """Verify a raw developer API key, enforcing active status, expiry, and owner status."""
    candidate = (raw_key or "").strip()
    if not candidate.startswith("omni_") or len(candidate) < 20:
        return None

    digest = hash_secret_token(candidate)
    row = db.scalar(select(APIKey).where(APIKey.key_digest == digest))
    if row is None or not constant_time_equals(row.key_digest, digest):
        return None

    now = datetime.now(UTC)
    if not row.is_active or row.revoked_at is not None:
        return None
    if row.expires_at is not None and _as_utc(row.expires_at) <= now:
        return None

    user = db.get(User, row.user_id)
    if user is None or not user.is_active:
        return None

    # Throttle last_used_at writes to avoid excessive SQLite write lock contention.
    should_update_last_used = (
        row.last_used_at is None
        or (now - _as_utc(row.last_used_at)).total_seconds()
        >= _LAST_USED_UPDATE_INTERVAL_SECONDS
    )
    if should_update_last_used:
        try:
            row.last_used_at = now
            db.commit()
        except SQLAlchemyError:
            db.rollback()

    scopes = frozenset(parse_scopes_string(row.scopes))
    return user, row, scopes
