"""Cryptographic primitives, password hashing, JWT tokens, and input validation helpers."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import hashlib
import hmac
import secrets
from typing import Any
from uuid import UUID, uuid4

from email_validator import EmailNotValidError, validate_email
import jwt
from jwt import InvalidTokenError
from pwdlib import PasswordHash
from pwdlib.hashers.argon2 import Argon2Hasher

from backend.core.config import Settings

SUPPORTED_API_SCOPES: frozenset[str] = frozenset(
    {
        "agents:read",
        "agents:write",
        "sessions:read",
        "sessions:write",
        "inference:execute",
        "knowledge:read",
        "knowledge:write",
        "tools:read",
        "tools:write",
        "tools:execute",
    }
)

_PASSWORD_HASHER = PasswordHash((Argon2Hasher(),))
_INSECURE_SECRET_MARKERS = (
    "changeme",
    "change-me",
    "secret-key",
    "replace-with",
    "your-secret",
    "insecure",
    "default",
    "example",
)


class AuthConfigurationError(RuntimeError):
    """Raised when required authentication secrets or settings are missing or unsafe."""


class SecurityValidationError(ValueError):
    """Raised when an email or password fails validation rules."""


class TokenVerificationError(ValueError):
    """Raised when a JWT access token fails signature, expiry, or claim checks."""


def validate_auth_settings(settings: Settings) -> None:
    """Ensure signing secrets and auth configuration are safe for server startup."""
    secret = (settings.JWT_SECRET_KEY or "").strip()
    if not secret:
        raise AuthConfigurationError(
            "JWT_SECRET_KEY is not configured. Set a strong random secret (>= 32 characters) in .env or environment variables."
        )
    if len(secret) < 32:
        raise AuthConfigurationError(
            "JWT_SECRET_KEY must be at least 32 characters long."
        )
    lowered = secret.lower()
    if any(marker in lowered for marker in _INSECURE_SECRET_MARKERS):
        raise AuthConfigurationError(
            "JWT_SECRET_KEY appears to use a placeholder or weak value. Generate a high-entropy random secret."
        )
    if settings.JWT_ALGORITHM not in {"HS256", "HS384", "HS512"}:
        raise AuthConfigurationError(
            f"Unsupported JWT_ALGORITHM '{settings.JWT_ALGORITHM}'. Use HS256, HS384, or HS512."
        )
    if settings.COOKIE_SAMESITE == "none" and not settings.COOKIE_SECURE:
        raise AuthConfigurationError(
            "COOKIE_SAMESITE='none' requires COOKIE_SECURE=True."
        )


def normalize_and_validate_email(email: str) -> str:
    """Validate and return a normalized lowercase email address."""
    raw = (email or "").strip()
    try:
        info = validate_email(raw, check_deliverability=False)
    except EmailNotValidError as exc:
        raise SecurityValidationError(f"Invalid email address: {exc}") from exc
    return info.normalized.lower()


def validate_password_strength(password: str) -> str:
    """Validate password length and basic character diversity."""
    if not password or len(password) < 8:
        raise SecurityValidationError("Password must be at least 8 characters long.")
    if len(password) > 128:
        raise SecurityValidationError("Password must not exceed 128 characters.")
    if password.strip() == "":
        raise SecurityValidationError("Password must not be blank.")
    has_letter = any(ch.isalpha() for ch in password)
    has_digit = any(ch.isdigit() for ch in password)
    if not (has_letter and has_digit):
        raise SecurityValidationError(
            "Password must contain at least one letter and one digit."
        )
    return password


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    return _PASSWORD_HASHER.hash(password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against its stored Argon2id hash."""
    if not plain_password or not password_hash:
        return False
    try:
        return bool(_PASSWORD_HASHER.verify(plain_password, password_hash))
    except Exception:
        return False


def create_access_token(
    *,
    user_id: UUID,
    email: str,
    is_admin: bool,
    settings: Settings,
) -> tuple[str, int]:
    """Create a signed short-lived JWT access token and return (token, ttl_seconds)."""
    validate_auth_settings(settings)
    now = datetime.now(UTC)
    ttl_seconds = int(settings.JWT_ACCESS_TOKEN_EXPIRE_MINUTES) * 60
    expires_at = now + timedelta(seconds=ttl_seconds)
    payload: dict[str, Any] = {
        "sub": str(user_id),
        "email": email,
        "is_admin": bool(is_admin),
        "type": "access",
        "iss": settings.JWT_ISSUER,
        "aud": settings.JWT_AUDIENCE,
        "iat": now,
        "exp": expires_at,
        "jti": str(uuid4()),
    }
    token = jwt.encode(
        payload,
        settings.JWT_SECRET_KEY,
        algorithm=settings.JWT_ALGORITHM,
    )
    return token, ttl_seconds


def decode_access_token(token: str, settings: Settings) -> dict[str, Any]:
    """Decode and strictly verify signature, expiration, issuer, audience, and type."""
    validate_auth_settings(settings)
    try:
        payload = jwt.decode(
            token,
            settings.JWT_SECRET_KEY,
            algorithms=[settings.JWT_ALGORITHM],
            issuer=settings.JWT_ISSUER,
            audience=settings.JWT_AUDIENCE,
            options={"require": ["sub", "exp", "iss", "aud", "type"]},
        )
    except InvalidTokenError as exc:
        raise TokenVerificationError("Invalid or expired access token.") from exc

    if payload.get("type") != "access":
        raise TokenVerificationError("Invalid token type.")
    try:
        UUID(str(payload["sub"]))
    except ValueError as exc:
        raise TokenVerificationError("Invalid token subject.") from exc
    return payload


def hash_secret_token(raw_token: str) -> str:
    """Compute a SHA-256 hex digest for high-entropy refresh tokens and API keys."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def constant_time_equals(a: str, b: str) -> bool:
    """Compare two strings using constant-time comparison."""
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def generate_refresh_token() -> tuple[str, str]:
    """Generate a high-entropy refresh token and its SHA-256 digest."""
    raw = f"omni_rt_{secrets.token_urlsafe(48)}"
    return raw, hash_secret_token(raw)


def generate_api_key() -> tuple[str, str, str]:
    """Generate a developer API key returning (raw_key, non_secret_prefix, sha256_digest)."""
    raw = f"omni_{secrets.token_urlsafe(32)}"
    prefix = raw[:13]
    return raw, prefix, hash_secret_token(raw)


def parse_scopes_string(scopes_csv: str) -> list[str]:
    """Parse comma-separated scopes into an ordered list of unique valid scopes."""
    seen: set[str] = set()
    parsed: list[str] = []
    for item in (scopes_csv or "").split(","):
        scope = item.strip()
        if scope and scope in SUPPORTED_API_SCOPES and scope not in seen:
            seen.add(scope)
            parsed.append(scope)
    return parsed
