"""Vector serialization, dimension validation, and chunk/embedding persistence helpers."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

VECTOR_FORMAT_FLOAT32_LE = "float32_le"


def serialize_float32_le(
    vector: np.ndarray,
    *,
    expected_dim: int,
    require_normalized: bool = True,
) -> bytes:
    """Validate finite 1D vector & L2 norm and pack as little-endian IEEE 754 Float32 bytes."""
    arr = np.asarray(vector, dtype="<f4").reshape(-1)
    if arr.size != expected_dim:
        raise ValueError(
            f"Vector dimension mismatch: expected {expected_dim}, got {arr.size}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Vector contains NaN or infinite values.")

    if require_normalized:
        norm = float(np.linalg.norm(arr))
        if not math.isfinite(norm) or abs(norm - 1.0) > 1e-2:
            raise ValueError(
                f"Expected L2-normalized vector (norm ~1.0), got norm={norm:.4f}."
            )

    blob = arr.tobytes()
    expected_bytes = expected_dim * 4
    if len(blob) != expected_bytes:
        raise ValueError(
            f"Serialized vector byte length mismatch: expected {expected_bytes}, got {len(blob)}."
        )
    return blob


def deserialize_float32_le(blob: bytes, *, expected_dim: int) -> np.ndarray:
    """Unpack little-endian IEEE 754 Float32 bytes into a validated 1D Float32 NumPy array."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise ValueError("Vector payload must be binary bytes.")
    raw = bytes(blob)
    expected_bytes = expected_dim * 4
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Stored vector byte length {len(raw)} does not match expected {expected_bytes} bytes for dim={expected_dim}."
        )
    arr = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Deserialized vector contains NaN or infinite values.")
    return arr


def validate_embedding_compatibility(
    *,
    stored_model: str,
    stored_revision: str,
    stored_dim: int,
    active_model: str,
    active_revision: str,
    active_dim: int,
) -> bool:
    """Return True only when stored embedding model, revision, and dimension match active engine."""
    return (
        stored_model == active_model
        and stored_revision == active_revision
        and int(stored_dim) == int(active_dim)
    )


def summarize_chunk_embedding_status(chunk_rows: list[Any], *, active_model: str) -> dict[str, Any]:
    """Summarize stored chunk and embedding counts for diagnostics without returning full text."""
    return {
        "chunk_count": len(chunk_rows),
        "active_model": active_model,
    }
