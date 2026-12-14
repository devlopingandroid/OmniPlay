"""Phase 5.1 deterministic tests for document uploads, quotas, deduplication, and safe storage."""

from __future__ import annotations

import hashlib
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from backend.core.config import Settings, get_settings
from backend.main import app
from backend.models.document import validate_document_transition
from backend.services.storage_service import (
    StorageSecurityError,
    get_storage_root,
    resolve_safe_storage_path,
)


def _minimal_pdf_bytes(text: str = "OmniPlay KB Policy") -> bytes:
    """Construct a tiny structurally valid single-page PDF byte stream."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n",
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        f"5 0 obj << /Length {len(stream)} >> stream\n".encode("ascii") + stream + b"\nendstream endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for o in objs:
        offsets.append(len(out))
        out.extend(o)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs)+1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(f"trailer << /Size {len(objs)+1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF".encode("ascii"))
    return bytes(out)


def test_document_upload_dedup_traversal_cleanup_and_delete(kb_env) -> None:
    """Verify PDF/TXT/MD uploads, path traversal stripping, dedup, listing, and deletion."""
    client: TestClient = kb_env["client"]
    storage_dir: Path = kb_env["storage_dir"]
    bob_headers = kb_env["bob"]["headers"]

    kb = client.post("/api/v1/knowledge-bases", json={"name": "Product KB"}).json()
    kb_id = kb["id"]

    # Path traversal attempt in filename is stripped safely and internal UUID key is used
    md_content = b"# OmniPlay Overview\n\nLocal voice AI runs privately.\n"
    resp = client.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        files={"file": ("../../etc/../../../handbook.md", md_content, "text/markdown")},
    )
    assert resp.status_code == 201, resp.text
    doc = resp.json()
    assert doc["original_filename"] == "handbook.md"
    assert doc["file_type"] == "markdown"
    assert doc["file_size"] == len(md_content)
    assert doc["sha256_hash"] == hashlib.sha256(md_content).hexdigest()
    assert doc["status"] == "uploaded"
    assert ".." not in doc["storage_key"]
    stored_file = storage_dir / doc["storage_key"]
    assert stored_file.is_file()
    assert str(storage_dir.resolve()) not in doc["storage_key"]

    # UTF-8 BOM text upload accepted
    txt_bytes = b"\xef\xbb\xbfSupport hours are Monday to Friday 9am to 6pm IST.\n"
    txt_resp = client.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        files={"file": ("hours.txt", txt_bytes, "text/plain")},
    )
    assert txt_resp.status_code == 201
    assert txt_resp.json()["file_type"] == "txt"

    # Valid PDF header accepted
    pdf_bytes = _minimal_pdf_bytes()
    pdf_resp = client.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        files={"file": ("policy.pdf", pdf_bytes, "application/pdf")},
    )
    assert pdf_resp.status_code == 201
    assert pdf_resp.json()["file_type"] == "pdf"

    # Duplicate content in same KB rejected cleanly (409) without creating leftover files
    files_before = set(storage_dir.rglob("*"))
    dup_resp = client.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        files={"file": ("duplicate_handbook.md", md_content, "text/markdown")},
    )
    assert dup_resp.status_code == 409
    assert set(storage_dir.rglob("*")) == files_before
    assert not list(storage_dir.rglob("*.part"))

    # Cross-user access blocked (404)
    assert client.get(f"/api/v1/documents/{doc['id']}", headers=bob_headers).status_code == 404
    assert client.delete(f"/api/v1/documents/{doc['id']}", headers=bob_headers).status_code == 404

    # Listing supports deterministic pagination
    listed = client.get(f"/api/v1/knowledge-bases/{kb_id}/documents?limit=2&offset=0").json()
    assert listed["total"] == 3
    assert len(listed["items"]) == 2

    # Deletion removes DB row and private file on disk cleanly
    del_resp = client.delete(f"/api/v1/documents/{doc['id']}")
    assert del_resp.status_code == 204
    assert not stored_file.exists()
    assert client.get(f"/api/v1/documents/{doc['id']}").status_code == 404

    # Re-uploading same content after deletion succeeds
    reup = client.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        files={"file": ("handbook.md", md_content, "text/markdown")},
    )
    assert reup.status_code == 201


def test_document_upload_rejections_quotas_and_storage_path_guards(kb_env, tmp_path: Path) -> None:
    """Verify extension/magic/binary/size/quota rejections and private storage boundary guards."""
    client: TestClient = kb_env["client"]
    storage_dir: Path = kb_env["storage_dir"]
    base_settings: Settings = kb_env["settings"]

    kb = client.post("/api/v1/knowledge-bases", json={"name": "Strict KB"}).json()
    kb_id = kb["id"]

    # Disallowed extensions & spoofed binary content & null bytes & empty files
    bad_cases = [
        ("script.exe", b"MZbinary", "application/octet-stream"),
        ("malware.html", b"<script>alert(1)</script>", "text/html"),
        ("fake.pdf", b"not a real pdf header", "application/pdf"),
        ("binary.txt", b"hello\x00world", "text/plain"),
        ("spoofed_png.md", b"\x89PNG\r\n\x1a\n", "text/markdown"),
        ("empty.txt", b"", "text/plain"),
        ("bad_utf8.txt", b"\xff\xfe\xfd", "text/plain"),
    ]
    for fname, body, ctype in bad_cases:
        r = client.post(
            f"/api/v1/knowledge-bases/{kb_id}/documents",
            files={"file": (fname, body, ctype)},
        )
        assert r.status_code == 422, f"{fname}: got {r.status_code} {r.text}"
        assert not list(storage_dir.rglob("*.part"))

    # Inactive KB upload rejected cleanly
    kb_inactive = client.post("/api/v1/knowledge-bases", json={"name": "Temp KB"}).json()
    client.delete(f"/api/v1/knowledge-bases/{kb_inactive['id']}")
    assert (
        client.post(
            f"/api/v1/knowledge-bases/{kb_inactive['id']}/documents",
            files={"file": ("ok.txt", b"Hello.", "text/plain")},
        ).status_code
        == 422
    )

    # Size & KB quota enforcement
    tight_settings = Settings(
        DATABASE_URL=kb_env["database_url"],
        KNOWLEDGE_STORAGE_DIR=str(storage_dir),
        KNOWLEDGE_MAX_UPLOAD_BYTES=50,
        KNOWLEDGE_KB_QUOTA_BYTES=60,
        KNOWLEDGE_USER_QUOTA_BYTES=100,
        KNOWLEDGE_AUTO_PROCESS_ON_UPLOAD=False,
        RATE_LIMIT_ENABLED=False,
    )
    app.dependency_overrides[get_settings] = lambda: tight_settings

    too_big = client.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        files={"file": ("big.txt", b"A" * 51, "text/plain")},
    )
    assert too_big.status_code == 413

    assert (
        client.post(
            f"/api/v1/knowledge-bases/{kb_id}/documents",
            files={"file": ("one.txt", b"B" * 40, "text/plain")},
        ).status_code
        == 201
    )
    quota_hit = client.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        files={"file": ("two.txt", b"C" * 30, "text/plain")},
    )
    assert quota_hit.status_code == 413
    assert not list(storage_dir.rglob("*.part"))

    # Storage path traversal & public frontend rejection guards
    with pytest.raises(StorageSecurityError):
        resolve_safe_storage_path(storage_dir, "../escape.txt")
    with pytest.raises(StorageSecurityError):
        resolve_safe_storage_path(storage_dir, "/absolute.txt")
    with pytest.raises(StorageSecurityError):
        get_storage_root(Settings(KNOWLEDGE_STORAGE_DIR="frontend/playground"))

    # Document state-machine enforcement (cannot mark ready with 0 chunks/embeddings)
    with pytest.raises(ValueError):
        validate_document_transition("uploaded", "ready", chunk_count=1, embedded_chunk_count=1)
    with pytest.raises(ValueError):
        validate_document_transition("embedding", "ready", chunk_count=3, embedded_chunk_count=2)
    validate_document_transition("embedding", "ready", chunk_count=3, embedded_chunk_count=3)

    app.dependency_overrides[get_settings] = lambda: base_settings
    assert tmp_path.exists()
    assert uuid4()
