"""REST API endpoints for uploading, listing, inspecting, and deleting KB documents."""

from __future__ import annotations

from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from sqlalchemy.orm import Session

from backend.core.config import Settings, get_settings
from backend.core.database import get_db
from backend.core.dependencies import Principal, require_scopes
from backend.schemas.document import (
    DocumentChunkListResponse,
    DocumentChunkResponse,
    DocumentListResponse,
    DocumentProcessResponse,
    DocumentResponse,
    DocumentStatusResponse,
)
from backend.services import document_service as doc_service
from backend.services.document_service import (
    DocumentNotFoundError,
    DocumentServiceError,
    DuplicateDocumentError,
)
from backend.services.ingestion_manager import (
    DocumentProcessingConflictError,
    IngestionManager,
    IngestionQueueFullError,
)
from backend.services.knowledge_base_service import (
    KnowledgeBaseError,
    KnowledgeBaseInactiveError,
    KnowledgeBaseNotFoundError,
)
from backend.services.model_manager import ModelManager, get_model_manager
from backend.services.storage_service import (
    InvalidDocumentError,
    QuotaExceededError,
    StorageSecurityError,
    UploadTooLargeError,
)

router = APIRouter(tags=["Documents"])


def _resolve_ingestion_manager(
    request: Request,
    db: Session,
    settings: Settings,
    model_manager: ModelManager,
) -> IngestionManager:
    """Return active IngestionManager bound to the active request DB engine and settings."""
    current = getattr(request.app.state, "ingestion_manager", None)
    db_bind = db.get_bind()
    if (
        current is not None
        and getattr(current, "_db_bind", None) is db_bind
        and getattr(current, "_settings", None) == settings
    ):
        return current

    if current is not None:
        current.shutdown(timeout=1.0)
    mgr = IngestionManager(
        db_bind=db_bind,
        settings=settings,
        model_manager=model_manager,
    )
    mgr.start()
    request.app.state.ingestion_manager = mgr
    return mgr


@router.post(
    "/knowledge-bases/{knowledge_base_id}/documents",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a document into a Knowledge Base",
    description=(
        "Accepts multipart/form-data containing a `.pdf`, `.txt`, or `.md` file "
        "(max 10 MB default), verifies extension and file contents incrementally, "
        "stores the file privately outside web roots, detects SHA-256 duplicates, "
        "and enqueues background extraction/chunking/embedding when active."
    ),
)
async def upload_document_endpoint(
    knowledge_base_id: UUID,
    request: Request,
    file: UploadFile = File(..., description="Supported file: .pdf, .txt, or .md."),
    principal: Principal = Depends(require_scopes("knowledge:write")),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    model_manager: ModelManager = Depends(get_model_manager),
) -> DocumentResponse:
    """Validate and store an uploaded document without blocking on extraction/embeddings."""
    enqueue_fn = None
    if settings.KNOWLEDGE_AUTO_PROCESS_ON_UPLOAD:
        ingestion_manager = _resolve_ingestion_manager(
            request, db, settings, model_manager
        )
        enqueue_fn = ingestion_manager.enqueue_document

    try:
        doc = await doc_service.upload_document(
            db,
            kb_id=knowledge_base_id,
            owner_id=principal.user_id,
            upload=file,
            settings=settings,
            enqueue_fn=enqueue_fn,
        )
    except IngestionQueueFullError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except KnowledgeBaseNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge base not found.",
        ) from exc
    except UploadTooLargeError as exc:
        raise HTTPException(
            status_code=413,
            detail=str(exc),
        ) from exc
    except QuotaExceededError as exc:
        raise HTTPException(
            status_code=413,
            detail=str(exc),
        ) from exc
    except DuplicateDocumentError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except (InvalidDocumentError, KnowledgeBaseInactiveError, StorageSecurityError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except (DocumentServiceError, KnowledgeBaseError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process uploaded document metadata.",
        ) from exc

    return DocumentResponse.model_validate(doc)


@router.get(
    "/knowledge-bases/{knowledge_base_id}/documents",
    response_model=DocumentListResponse,
    status_code=status.HTTP_200_OK,
    summary="List documents inside a Knowledge Base",
)
def list_documents_endpoint(
    knowledge_base_id: UUID,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    status_filter: str | None = Query(default=None, alias="status"),
    principal: Principal = Depends(require_scopes("knowledge:read")),
    db: Session = Depends(get_db),
) -> DocumentListResponse:
    """List documents inside an owned knowledge base with deterministic sorting."""
    try:
        items, total = doc_service.list_documents(
            db,
            kb_id=knowledge_base_id,
            owner_id=principal.user_id,
            limit=limit,
            offset=offset,
            status_filter=status_filter,
        )
    except KnowledgeBaseNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge base not found.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except (DocumentServiceError, KnowledgeBaseError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to list documents.",
        ) from exc

    return DocumentListResponse(
        items=[DocumentResponse.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/documents/{document_id}",
    response_model=DocumentResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve metadata for a document",
)
def get_document_endpoint(
    document_id: UUID,
    principal: Principal = Depends(require_scopes("knowledge:read")),
    db: Session = Depends(get_db),
) -> DocumentResponse:
    """Retrieve document metadata enforcing knowledge-base ownership."""
    try:
        doc = doc_service.get_document(
            db,
            doc_id=document_id,
            owner_id=principal.user_id,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        ) from exc
    except DocumentServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve document.",
        ) from exc

    return DocumentResponse.model_validate(doc)


@router.delete(
    "/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Permanently delete a document and its artifacts",
)
def delete_document_endpoint(
    document_id: UUID,
    request: Request,
    principal: Principal = Depends(require_scopes("knowledge:write")),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> Response:
    """Delete a document, cancel pending ingestion, and remove its private file."""
    ingestion_manager = getattr(request.app.state, "ingestion_manager", None)
    cancel_fn = ingestion_manager.cancel_document if ingestion_manager is not None else None

    try:
        doc_service.delete_document(
            db,
            doc_id=document_id,
            owner_id=principal.user_id,
            settings=settings,
            cancel_fn=cancel_fn,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        ) from exc
    except DocumentServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete document.",
        ) from exc

    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/documents/{document_id}/status",
    response_model=DocumentStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Inspect document processing and embedding progress",
)
def get_document_status_endpoint(
    document_id: UUID,
    principal: Principal = Depends(require_scopes("knowledge:read")),
    db: Session = Depends(get_db),
) -> DocumentStatusResponse:
    """Return processing lifecycle status, counts, and timestamps for an owned document."""
    try:
        doc = doc_service.get_document(
            db,
            doc_id=document_id,
            owner_id=principal.user_id,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        ) from exc
    except DocumentServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve document status.",
        ) from exc

    return DocumentStatusResponse(
        document_id=doc.id,
        knowledge_base_id=doc.knowledge_base_id,
        status=doc.status,
        page_count=doc.page_count,
        character_count=doc.character_count,
        chunk_count=doc.chunk_count,
        embedded_chunk_count=doc.embedded_chunk_count,
        processing_error=doc.processing_error,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
        processed_at=doc.processed_at,
    )


@router.post(
    "/documents/{document_id}/process",
    response_model=DocumentProcessResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Enqueue extraction, chunking, and embedding for a document",
    description=(
        "Queue extraction, normalization, token-aware chunking, and local BGE embeddings "
        "for an uploaded, failed, or ready (reprocess) document."
    ),
)
def process_document_endpoint(
    document_id: UUID,
    request: Request,
    principal: Principal = Depends(require_scopes("knowledge:write")),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    model_manager: ModelManager = Depends(get_model_manager),
) -> DocumentProcessResponse:
    """Trigger asynchronous ingestion or controlled retry for an owned document."""
    try:
        doc = doc_service.get_document(
            db,
            doc_id=document_id,
            owner_id=principal.user_id,
        )
        ingestion_manager = _resolve_ingestion_manager(
            request, db, settings, model_manager
        )
        ingestion_manager.enqueue_document(doc.id)
        db.refresh(doc)
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        ) from exc
    except IngestionQueueFullError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except DocumentProcessingConflictError as exc:
        msg = str(exc)
        code = (
            status.HTTP_422_UNPROCESSABLE_CONTENT
            if "inactive" in msg.lower()
            else status.HTTP_409_CONFLICT
        )
        raise HTTPException(status_code=code, detail=msg) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except DocumentServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to enqueue document processing.",
        ) from exc

    return DocumentProcessResponse(
        document_id=doc.id,
        status=doc.status,
        queued=True,
        message="Document queued for extraction, chunking, and local embedding.",
    )


@router.get(
    "/documents/{document_id}/chunks",
    response_model=DocumentChunkListResponse,
    status_code=status.HTTP_200_OK,
    summary="List paginated extracted chunks for a document",
)
def list_document_chunks_endpoint(
    document_id: UUID,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    principal: Principal = Depends(require_scopes("knowledge:read")),
    db: Session = Depends(get_db),
) -> DocumentChunkListResponse:
    """Return ordered extracted text chunks belonging to an owned document."""
    try:
        items, total = doc_service.list_document_chunks(
            db,
            doc_id=document_id,
            owner_id=principal.user_id,
            limit=limit,
            offset=offset,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        ) from exc
    except DocumentServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to list document chunks.",
        ) from exc

    return DocumentChunkListResponse(
        document_id=document_id,
        items=[DocumentChunkResponse.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )
