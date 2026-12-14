"""Secure local filesystem storage for uploaded knowledge base documents."""

from __future__ import annotations

import codecs
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from uuid import UUID

from fastapi import UploadFile

from backend.core.config import Settings

ALLOWED_EXTENSION_TO_TYPE: dict[str, str] = {
    ".pdf": "pdf",
    ".txt": "txt",
    ".md": "markdown",
}

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class StorageSecurityError(ValueError):
    """Raised when a path or storage key violates traversal/symlink boundaries."""


class UploadTooLargeError(ValueError):
    """Raised when an uploaded file exceeds configured maximum size."""


class QuotaExceededError(ValueError):
    """Raised when an upload would exceed user or knowledge-base storage quotas."""


class InvalidDocumentError(ValueError):
    """Raised when uploaded file extension, size, encoding, or content is invalid."""


@dataclass(frozen=True)
class StagedUploadResult:
    """Validated incrementally saved temporary upload prior to DB commit & atomic move."""

    temp_path: Path
    final_path: Path
    storage_key: str
    original_filename: str
    file_type: str
    file_size: int
    sha256_hash: str


def sanitize_original_filename(raw_filename: str | None) -> tuple[str, str, str]:
    """Validate extension and extract a safe display filename without directory components."""
    candidate = (raw_filename or "").strip()
    if not candidate:
        raise InvalidDocumentError("Uploaded document must have a non-empty filename.")

    # Strip POSIX and Windows directory prefixes safely.
    name = PureWindowsPath(candidate).name
    name = PurePosixPath(name).name
    name = _CONTROL_CHAR_RE.sub("", name).strip()

    if not name or name in {".", ".."} or "/" in name or "\\" in name:
        raise InvalidDocumentError("Invalid document filename.")

    ext = Path(name).suffix.lower()
    if ext not in ALLOWED_EXTENSION_TO_TYPE:
        allowed = ", ".join(sorted(ALLOWED_EXTENSION_TO_TYPE.keys()))
        raise InvalidDocumentError(
            f"Unsupported document format '{ext or 'none'}'. Supported formats: {allowed}."
        )

    if len(name) > 200:
        stem = name[: 200 - len(ext)]
        name = f"{stem}{ext}"

    return name, ext, ALLOWED_EXTENSION_TO_TYPE[ext]


def get_storage_root(settings: Settings) -> Path:
    """Return resolved private storage root directory outside static/public web paths."""
    raw = (settings.KNOWLEDGE_STORAGE_DIR or "data/knowledge_bases").strip()
    root = Path(raw)
    if not root.is_absolute():
        root = (Path.cwd() / root).resolve()
    else:
        root = root.resolve()

    repo_frontend = (Path(__file__).resolve().parent.parent.parent / "frontend").resolve()
    if root == repo_frontend or root.is_relative_to(repo_frontend):
        raise StorageSecurityError(
            "Knowledge storage directory must not reside inside publicly served frontend paths."
        )
    root.mkdir(parents=True, exist_ok=True)
    return root


def build_storage_key(owner_id: UUID, kb_id: UUID, doc_id: UUID, ext: str) -> str:
    """Construct a deterministic non-user-controlled relative storage key."""
    if ext not in ALLOWED_EXTENSION_TO_TYPE:
        raise InvalidDocumentError(f"Unsupported extension '{ext}'.")
    return f"{owner_id}/{kb_id}/{doc_id}{ext}"


def resolve_safe_storage_path(storage_root: Path, storage_key: str) -> Path:
    """Resolve `storage_key` strictly inside `storage_root` blocking traversal and symlinks."""
    if not storage_key or storage_key.startswith(("/", "\\")) or "\\" in storage_key:
        raise StorageSecurityError("Invalid storage key format.")

    parts = PurePosixPath(storage_key).parts
    if not parts or any(part in {"", ".", ".."} for part in parts):
        raise StorageSecurityError("Path traversal detected in storage key.")

    resolved_root = storage_root.resolve()
    current = resolved_root
    for part in parts[:-1]:
        current = current / part
        if current.exists() and current.is_symlink():
            raise StorageSecurityError("Symlinks are not permitted inside knowledge storage.")

    target = current / parts[-1]
    if target.exists() and target.is_symlink():
        raise StorageSecurityError("Symlinks are not permitted for stored documents.")

    resolved_target = target.resolve()
    if not resolved_target.is_relative_to(resolved_root) or resolved_target == resolved_root:
        raise StorageSecurityError("Resolved path escapes knowledge storage boundary.")
    return resolved_target


def _validate_header_and_magic(sample: bytes, file_type: str) -> None:
    if not sample:
        raise InvalidDocumentError("Uploaded document is empty.")
    if file_type == "pdf":
        if not sample.lstrip().startswith(b"%PDF-"):
            raise InvalidDocumentError("File content does not match a valid PDF header.")
        return

    # Plain text / Markdown validation: reject PDF/ZIP/PNG/ELF/null binary payloads
    if b"\x00" in sample:
        raise InvalidDocumentError("Binary null bytes are not allowed in text or Markdown files.")
    stripped = sample.lstrip()
    if stripped.startswith((b"%PDF-", b"\x89PNG", b"PK\x03\x04", b"\x7fELF", b"MZ")):
        raise InvalidDocumentError("Binary payload does not match a UTF-8 text or Markdown file.")


def cleanup_path(path: Path | None) -> None:
    """Best-effort removal of a temporary or stored file without raising."""
    if path is None:
        return
    try:
        if path.exists() and path.is_file():
            path.unlink()
    except OSError:
        pass


def commit_staged_file(temp_path: Path, final_path: Path) -> None:
    """Atomically promote a staged temporary file into its final storage location."""
    final_path.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temp_path, final_path)


def delete_stored_file(settings: Settings, storage_key: str) -> None:
    """Safely remove a document file from private storage if present."""
    root = get_storage_root(settings)
    target = resolve_safe_storage_path(root, storage_key)
    cleanup_path(target)
    # Clean up empty KB / owner leaf folders cleanly without walking past root.
    for parent in (target.parent, target.parent.parent):
        try:
            if parent != root and parent.is_relative_to(root) and not any(parent.iterdir()):
                parent.rmdir()
        except OSError:
            break


async def save_upload_incrementally(
    upload: UploadFile,
    *,
    settings: Settings,
    owner_id: UUID,
    kb_id: UUID,
    doc_id: UUID,
    user_used_bytes: int,
    kb_used_bytes: int,
) -> StagedUploadResult:
    """Stream upload to a temp file while enforcing size, quota, magic, and SHA-256."""
    original_filename, ext, file_type = sanitize_original_filename(upload.filename)
    storage_root = get_storage_root(settings)
    storage_key = build_storage_key(owner_id, kb_id, doc_id, ext)
    final_path = resolve_safe_storage_path(storage_root, storage_key)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = final_path.parent / f".{doc_id}.part"

    max_upload = int(settings.KNOWLEDGE_MAX_UPLOAD_BYTES)
    user_quota = int(settings.KNOWLEDGE_USER_QUOTA_BYTES)
    kb_quota = int(settings.KNOWLEDGE_KB_QUOTA_BYTES)

    sha256 = hashlib.sha256()
    total_bytes = 0
    header_checked = False
    utf8_decoder = (
        codecs.getincrementaldecoder("utf-8")("strict")
        if file_type in {"txt", "markdown"}
        else None
    )

    try:
        with open(temp_path, "wb") as handle:
            while True:
                chunk = await upload.read(65536)
                if not chunk:
                    break

                total_bytes += len(chunk)
                if total_bytes > max_upload:
                    raise UploadTooLargeError(
                        f"Uploaded document exceeds maximum allowed size of {max_upload} bytes."
                    )
                if user_used_bytes + total_bytes > user_quota:
                    raise QuotaExceededError(
                        "User knowledge base storage quota exceeded."
                    )
                if kb_used_bytes + total_bytes > kb_quota:
                    raise QuotaExceededError(
                        "Knowledge base storage quota exceeded."
                    )

                if not header_checked:
                    _validate_header_and_magic(chunk[:64], file_type)
                    header_checked = True

                if utf8_decoder is not None:
                    if b"\x00" in chunk:
                        raise InvalidDocumentError(
                            "Uploaded text/Markdown file contains binary null bytes."
                        )
                    try:
                        decoded_part = utf8_decoder.decode(chunk, final=False)
                    except UnicodeDecodeError as exc:
                        raise InvalidDocumentError(
                            "Uploaded text/Markdown file is not valid UTF-8."
                        ) from exc
                    if decoded_part and _CONTROL_CHAR_RE.search(decoded_part):
                        raise InvalidDocumentError(
                            "Uploaded text/Markdown file contains unsupported binary control characters."
                        )

                sha256.update(chunk)
                handle.write(chunk)

        if total_bytes == 0:
            raise InvalidDocumentError("Uploaded document is empty.")

        if utf8_decoder is not None:
            try:
                trailing = utf8_decoder.decode(b"", final=True)
                if trailing and _CONTROL_CHAR_RE.search(trailing):
                    raise InvalidDocumentError(
                        "Uploaded text/Markdown file contains unsupported binary control characters."
                    )
            except UnicodeDecodeError as exc:
                raise InvalidDocumentError(
                    "Uploaded text/Markdown file contains truncated or invalid UTF-8 bytes."
                ) from exc

        return StagedUploadResult(
            temp_path=temp_path,
            final_path=final_path,
            storage_key=storage_key,
            original_filename=original_filename,
            file_type=file_type,
            file_size=total_bytes,
            sha256_hash=sha256.hexdigest(),
        )
    except Exception:
        cleanup_path(temp_path)
        raise
    finally:
        await upload.close()
