"""Fernet / MultiFernet encrypted integration credential management (fail-closed)."""

from __future__ import annotations

import base64
import logging
from uuid import UUID

from cryptography.fernet import Fernet, InvalidToken, MultiFernet
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from backend.core.config import Settings
from backend.models.base import utc_now
from backend.models.tool_credential import ToolCredential
from backend.schemas.tool_credential import ToolCredentialCreate, ToolCredentialUpdate

logger = logging.getLogger("voice_ai_platform.credential_service")


class CredentialConfigurationError(RuntimeError):
    """Raised when CREDENTIAL_ENCRYPTION_KEY is missing, invalid, or unsafe (fail-closed)."""


class CredentialNotFoundError(Exception):
    """Raised when the credential does not exist or belongs to another user."""


class CredentialConflictError(ValueError):
    """Raised on duplicate credential name per user."""


class CredentialRevokedError(ValueError):
    """Raised when a tool attempts to use a revoked or inactive credential."""


class CredentialServiceError(Exception):
    """Raised on sanitized database or cryptographic storage errors."""


def _build_fernet(settings: Settings) -> tuple[MultiFernet, int]:
    """Construct validated MultiFernet cipher separate from JWT signing secret."""
    raw = (settings.CREDENTIAL_ENCRYPTION_KEY or "").strip()
    if not raw:
        raise CredentialConfigurationError(
            "Credential encryption is unconfigured. Set CREDENTIAL_ENCRYPTION_KEY to enable external credentials."
        )
    keys = [k.strip() for k in raw.split(",") if k.strip()]
    if not keys:
        raise CredentialConfigurationError(
            "CREDENTIAL_ENCRYPTION_KEY must contain one or more valid Fernet keys."
        )
    if settings.JWT_SECRET_KEY and any(k == settings.JWT_SECRET_KEY for k in keys):
        raise CredentialConfigurationError(
            "CREDENTIAL_ENCRYPTION_KEY must be distinct from JWT_SECRET_KEY."
        )

    ciphers: list[Fernet] = []
    for k in keys:
        try:
            ciphers.append(Fernet(k.encode("utf-8")))
        except Exception as exc:
            raise CredentialConfigurationError(
                "Invalid CREDENTIAL_ENCRYPTION_KEY format; expected URL-safe base64 32-byte Fernet key."
            ) from exc

    version = max(1, int(getattr(settings, "CREDENTIAL_ENCRYPTION_KEY_VERSION", 1)))
    return MultiFernet(ciphers), version


def mask_secret(secret: str) -> str:
    """Return a non-reversible masked preview showing at most trailing 4 characters."""
    cleaned = secret or ""
    if len(cleaned) <= 4:
        return "****"
    return f"****{cleaned[-4:]}"


def _encrypt_secret(secret: str, settings: Settings) -> tuple[str, int]:
    cipher, version = _build_fernet(settings)
    token = cipher.encrypt(secret.encode("utf-8")).decode("utf-8")
    return token, version


def _decrypt_secret(encrypted_secret: str, settings: Settings) -> str:
    cipher, _ = _build_fernet(settings)
    try:
        return cipher.decrypt(encrypted_secret.encode("utf-8")).decode("utf-8")
    except InvalidToken as exc:
        raise CredentialConfigurationError(
            "Unable to decrypt stored credential with configured CREDENTIAL_ENCRYPTION_KEY."
        ) from exc


def create_credential(
    db: Session,
    *,
    owner_id: UUID,
    payload: ToolCredentialCreate,
    settings: Settings,
) -> ToolCredential:
    """Validate cipher configuration, encrypt plaintext secret at rest, and persist."""
    encrypted, key_version = _encrypt_secret(payload.secret, settings)
    row = ToolCredential(
        owner_id=owner_id,
        name=payload.name,
        credential_type=payload.credential_type,
        header_name=payload.header_name,
        encrypted_secret=encrypted,
        key_version=key_version,
        secret_mask=mask_secret(payload.secret),
        is_active=True,
    )
    try:
        db.add(row)
        db.commit()
        db.refresh(row)
    except IntegrityError as exc:
        db.rollback()
        raise CredentialConflictError(
            f"A credential named '{payload.name}' already exists."
        ) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Database failure creating credential for owner=%s.", owner_id)
        raise CredentialServiceError("Unable to store encrypted credential.") from exc

    logger.info("Created encrypted credential id=%s type=%s", row.id, row.credential_type)
    return row


def list_credentials(
    db: Session,
    *,
    owner_id: UUID,
    limit: int = 20,
    offset: int = 0,
    is_active: bool | None = None,
) -> tuple[list[ToolCredential], int]:
    """List owner-scoped sanitized credential metadata cleanly."""
    filters = [ToolCredential.owner_id == owner_id]
    if is_active is not None:
        filters.append(ToolCredential.is_active.is_(is_active))
    try:
        total = int(
            db.execute(select(func.count(ToolCredential.id)).where(*filters)).scalar_one()
        )
        items = list(
            db.execute(
                select(ToolCredential)
                .where(*filters)
                .order_by(ToolCredential.created_at.desc(), ToolCredential.id.asc())
                .limit(limit)
                .offset(offset)
            )
            .scalars()
            .all()
        )
    except SQLAlchemyError as exc:
        raise CredentialServiceError("Unable to list credentials.") from exc
    return items, total


def get_credential(
    db: Session,
    credential_id: UUID,
    *,
    owner_id: UUID,
) -> ToolCredential:
    """Retrieve one owner-scoped credential record without decrypting secret."""
    try:
        row = db.scalar(
            select(ToolCredential).where(
                ToolCredential.id == credential_id,
                ToolCredential.owner_id == owner_id,
            )
        )
    except SQLAlchemyError as exc:
        raise CredentialServiceError("Unable to retrieve credential.") from exc
    if row is None:
        raise CredentialNotFoundError(f"Credential {credential_id} not found.")
    return row


def update_credential(
    db: Session,
    credential_id: UUID,
    payload: ToolCredentialUpdate,
    *,
    owner_id: UUID,
    settings: Settings,
) -> ToolCredential:
    """Rotate secret, update metadata, or toggle revocation status safely."""
    row = get_credential(db, credential_id, owner_id=owner_id)
    updates = payload.model_dump(exclude_unset=True)
    if not updates:
        return row

    if "name" in updates and updates["name"] is not None:
        row.name = updates["name"]
    if "header_name" in updates:
        row.header_name = updates["header_name"]
    if "secret" in updates and updates["secret"] is not None:
        new_secret = updates["secret"]
        if row.credential_type == "basic" and ":" not in new_secret:
            raise ValueError("Basic credentials must be formatted as 'username:password'.")
        encrypted, key_version = _encrypt_secret(new_secret, settings)
        row.encrypted_secret = encrypted
        row.key_version = key_version
        row.secret_mask = mask_secret(new_secret)
        row.last_rotated_at = utc_now()
    if "is_active" in updates and updates["is_active"] is not None:
        active = bool(updates["is_active"])
        row.is_active = active
        row.revoked_at = None if active else utc_now()

    row.updated_at = utc_now()
    try:
        db.commit()
        db.refresh(row)
    except IntegrityError as exc:
        db.rollback()
        raise CredentialConflictError("Credential name conflicts with an existing record.") from exc
    except SQLAlchemyError as exc:
        db.rollback()
        raise CredentialServiceError("Unable to update credential.") from exc

    return row


def revoke_or_delete_credential(
    db: Session,
    credential_id: UUID,
    *,
    owner_id: UUID,
) -> None:
    """Revoke and delete a credential safely cleanly detaching any references."""
    row = get_credential(db, credential_id, owner_id=owner_id)
    try:
        db.delete(row)
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise CredentialServiceError("Unable to delete credential.") from exc
    logger.info("Deleted credential id=%s", credential_id)


def resolve_credential_headers(
    db: Session,
    *,
    credential_id: UUID,
    owner_id: UUID,
    settings: Settings,
) -> tuple[dict[str, str], str]:
    """Decrypt an active same-owner credential into outbound HTTP headers + raw secret for HMAC."""
    row = get_credential(db, credential_id, owner_id=owner_id)
    if not row.is_active or row.revoked_at is not None:
        raise CredentialRevokedError(
            "Referenced external API credential is inactive or revoked."
        )

    plaintext = _decrypt_secret(row.encrypted_secret, settings)
    if "\r" in plaintext or "\n" in plaintext or "\x00" in plaintext:
        raise CredentialServiceError("Decrypted credential contains unsafe header characters.")

    if row.credential_type == "bearer":
        header_name = row.header_name or "Authorization"
        return {header_name: f"Bearer {plaintext}"}, plaintext
    if row.credential_type == "api_key":
        header_name = row.header_name or "X-API-Key"
        return {header_name: plaintext}, plaintext
    if row.credential_type == "basic":
        encoded = base64.b64encode(plaintext.encode("utf-8")).decode("ascii")
        header_name = row.header_name or "Authorization"
        return {header_name: f"Basic {encoded}"}, plaintext

    raise CredentialServiceError(f"Unsupported credential type '{row.credential_type}'.")
