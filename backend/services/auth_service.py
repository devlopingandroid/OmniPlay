"""Authentication, refresh token rotation, and admin bootstrap services."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from backend.core.config import Settings
from backend.core.security import (
    SecurityValidationError,
    create_access_token,
    generate_refresh_token,
    hash_password,
    hash_secret_token,
    normalize_and_validate_email,
    validate_password_strength,
    verify_password,
)
from backend.models.agent import Agent
from backend.models.refresh_token import RefreshToken
from backend.models.user import User


class AuthServiceError(Exception):
    """Base error raised by authentication service operations."""


class RegistrationDisabledError(AuthServiceError):
    """Raised when public user registration is disabled."""


class DuplicateEmailError(AuthServiceError):
    """Raised when an email address is already registered."""


class AuthValidationError(AuthServiceError):
    """Raised when registration or credential inputs fail validation."""


class InvalidCredentialsError(AuthServiceError):
    """Raised when email/password verification fails."""


class InactiveUserError(AuthServiceError):
    """Raised when an inactive user attempts authentication or token use."""


class RefreshTokenError(AuthServiceError):
    """Raised when a refresh token is missing, expired, revoked, or replayed."""


def _as_utc(dt: datetime) -> datetime:
    """Normalize naive datetimes (e.g., from SQLite) as UTC-aware."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def register_user(
    db: Session,
    *,
    email: str,
    display_name: str,
    password: str,
    settings: Settings,
    is_admin: bool = False,
    enforce_public_flag: bool = True,
) -> User:
    """Create a new user account with Argon2id password hashing."""
    if enforce_public_flag and not settings.PUBLIC_REGISTRATION_ENABLED:
        raise RegistrationDisabledError(
            "Public user registration is disabled on this server."
        )

    try:
        normalized_email = normalize_and_validate_email(email)
        validate_password_strength(password)
    except SecurityValidationError as exc:
        raise AuthValidationError(str(exc)) from exc

    cleaned_name = (display_name or "").strip()
    if not cleaned_name:
        raise AuthValidationError("Display name must not be empty.")

    existing = db.scalar(select(User).where(User.email == normalized_email))
    if existing is not None:
        raise DuplicateEmailError("An account with this email already exists.")

    user = User(
        email=normalized_email,
        display_name=cleaned_name,
        password_hash=hash_password(password),
        is_active=True,
        is_admin=is_admin,
    )
    try:
        db.add(user)
        db.commit()
        db.refresh(user)
        return user
    except IntegrityError as exc:
        db.rollback()
        raise DuplicateEmailError("An account with this email already exists.") from exc
    except SQLAlchemyError as exc:
        db.rollback()
        raise AuthServiceError("Failed to register user.") from exc


def authenticate_user(db: Session, *, email: str, password: str) -> User:
    """Verify email and password without leaking account existence."""
    try:
        normalized_email = normalize_and_validate_email(email)
    except SecurityValidationError as exc:
        raise InvalidCredentialsError("Invalid email or password.") from exc

    user = db.scalar(select(User).where(User.email == normalized_email))
    if user is None or not verify_password(password, user.password_hash):
        raise InvalidCredentialsError("Invalid email or password.")

    if not user.is_active:
        raise InactiveUserError("User account is inactive.")

    return user


def issue_token_pair(
    db: Session,
    *,
    user: User,
    settings: Settings,
    family_id: UUID | None = None,
) -> tuple[str, int, str]:
    """Issue a signed JWT access token and persist a rotated refresh token."""
    access_token, expires_in = create_access_token(
        user_id=user.id,
        email=user.email,
        is_admin=user.is_admin,
        settings=settings,
    )
    raw_refresh, digest = generate_refresh_token()
    now = datetime.now(UTC)
    expires_at = now + timedelta(days=int(settings.REFRESH_TOKEN_EXPIRE_DAYS))

    row = RefreshToken(
        user_id=user.id,
        token_digest=digest,
        family_id=family_id or uuid4(),
        expires_at=expires_at,
    )
    try:
        db.add(row)
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise AuthServiceError("Failed to issue authentication session.") from exc

    return access_token, expires_in, raw_refresh


def _revoke_token_family(db: Session, family_id: UUID, now: datetime) -> None:
    """Revoke every active refresh token belonging to a rotation family."""
    db.execute(
        update(RefreshToken)
        .where(
            RefreshToken.family_id == family_id,
            RefreshToken.revoked_at.is_(None),
        )
        .values(revoked_at=now)
    )


def rotate_refresh_token(
    db: Session,
    *,
    raw_refresh_token: str,
    settings: Settings,
) -> tuple[User, str, int, str]:
    """Validate and rotate a refresh token, revoking the family on replay."""
    if not raw_refresh_token or not raw_refresh_token.strip():
        raise RefreshTokenError("Refresh token is required.")

    digest = hash_secret_token(raw_refresh_token.strip())
    token_row = db.scalar(select(RefreshToken).where(RefreshToken.token_digest == digest))
    if token_row is None:
        raise RefreshTokenError("Invalid or expired refresh token.")

    now = datetime.now(UTC)

    if token_row.revoked_at is not None or token_row.replaced_by_id is not None:
        try:
            _revoke_token_family(db, token_row.family_id, now)
            db.commit()
        except SQLAlchemyError:
            db.rollback()
        raise RefreshTokenError("Refresh token reuse detected. Session revoked.")

    if _as_utc(token_row.expires_at) <= now:
        try:
            token_row.revoked_at = now
            db.commit()
        except SQLAlchemyError:
            db.rollback()
        raise RefreshTokenError("Invalid or expired refresh token.")

    user = db.get(User, token_row.user_id)
    if user is None or not user.is_active:
        try:
            _revoke_token_family(db, token_row.family_id, now)
            db.commit()
        except SQLAlchemyError:
            db.rollback()
        raise RefreshTokenError("User account is unavailable or inactive.")

    new_raw, new_digest = generate_refresh_token()
    new_row = RefreshToken(
        id=uuid4(),
        user_id=user.id,
        token_digest=new_digest,
        family_id=token_row.family_id,
        expires_at=now + timedelta(days=int(settings.REFRESH_TOKEN_EXPIRE_DAYS)),
    )
    try:
        db.add(new_row)
        db.flush()
        token_row.revoked_at = now
        token_row.replaced_by_id = new_row.id
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise AuthServiceError("Failed to rotate refresh token.") from exc

    access_token, expires_in = create_access_token(
        user_id=user.id,
        email=user.email,
        is_admin=user.is_admin,
        settings=settings,
    )
    return user, access_token, expires_in, new_raw


def revoke_refresh_token(db: Session, *, raw_refresh_token: str | None) -> bool:
    """Revoke the refresh token and its token family upon logout."""
    if not raw_refresh_token or not raw_refresh_token.strip():
        return False

    digest = hash_secret_token(raw_refresh_token.strip())
    token_row = db.scalar(select(RefreshToken).where(RefreshToken.token_digest == digest))
    if token_row is None:
        return False

    now = datetime.now(UTC)
    try:
        _revoke_token_family(db, token_row.family_id, now)
        db.commit()
        return True
    except SQLAlchemyError as exc:
        db.rollback()
        raise AuthServiceError("Failed to revoke refresh token.") from exc


def assign_legacy_agents_to_user(db: Session, *, target_user_id: UUID) -> int:
    """Explicitly assign unowned legacy agents (owner_id IS NULL) to a user."""
    user = db.get(User, target_user_id)
    if user is None or not user.is_active:
        raise AuthValidationError("Target owner user must exist and be active.")

    try:
        result = db.execute(
            update(Agent)
            .where(Agent.owner_id.is_(None))
            .values(owner_id=target_user_id)
        )
        db.commit()
        return int(result.rowcount or 0)
    except SQLAlchemyError as exc:
        db.rollback()
        raise AuthServiceError("Failed to assign legacy agents.") from exc
