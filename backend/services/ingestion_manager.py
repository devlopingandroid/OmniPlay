"""Bounded single-worker document ingestion queue with restart recovery and voice yield."""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from backend.core.config import Settings
from backend.models.base import utc_now
from backend.models.document import Document, validate_document_transition
from backend.models.knowledge_base import KnowledgeBase
from backend.services.document_processor import IngestionMetrics, process_document_pipeline

logger = logging.getLogger("voice_ai_platform.ingestion_manager")


class IngestionQueueFullError(RuntimeError):
    """Raised when the bounded ingestion queue has reached capacity."""


class DocumentProcessingConflictError(ValueError):
    """Raised when a document is already queued/processing or KB is inactive."""


class IngestionManager:
    """Bounded single-process document ingestion worker integrated with ModelManager."""

    def __init__(
        self,
        *,
        db_bind: Any,
        settings: Settings,
        model_manager: Any,
    ) -> None:
        self._db_bind = db_bind
        self._settings = settings
        self._model_manager = model_manager
        self._queue: queue.Queue[UUID | None] = queue.Queue(
            maxsize=max(1, int(settings.KNOWLEDGE_QUEUE_MAX_SIZE))
        )
        self._state_lock = threading.Lock()
        self._pending_or_active: set[UUID] = set()
        self._cancelled: set[UUID] = set()
        self._active_doc_id: UUID | None = None
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._metrics_by_doc: dict[UUID, IngestionMetrics] = {}

    def recover_interrupted_jobs(self) -> int:
        """Mark stale queued/processing/embedding documents from prior crashes as failed."""
        session_factory = sessionmaker(
            bind=self._db_bind,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
        )
        db = session_factory()
        recovered = 0
        try:
            stale_docs = list(
                db.execute(
                    select(Document).where(
                        Document.status.in_(("queued", "processing", "embedding"))
                    )
                ).scalars().all()
            )
            for doc in stale_docs:
                doc.status = "failed"
                doc.processing_error = (
                    "Document processing was interrupted before completion. Retry processing."
                )
                doc.updated_at = utc_now()
                recovered += 1
            if recovered:
                db.commit()
                logger.warning("Recovered %d interrupted document ingestion job(s).", recovered)
            return recovered
        except Exception:
            db.rollback()
            logger.exception("Failed checking for interrupted document ingestion jobs.")
            return 0
        finally:
            db.close()

    def start(self) -> None:
        """Recover interrupted jobs and launch the bounded background worker thread."""
        with self._state_lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self.recover_interrupted_jobs()
            self._stop_event.clear()
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="omniplay-doc-ingestion",
                daemon=True,
            )
            self._worker.start()

    def is_cancelled(self, doc_id: UUID) -> bool:
        """Return True when document deletion/cancellation or shutdown was requested."""
        with self._state_lock:
            return doc_id in self._cancelled or self._stop_event.is_set()

    def cancel_document(self, doc_id: UUID) -> None:
        """Signal any pending or active ingestion job for `doc_id` to abort cleanly."""
        with self._state_lock:
            self._cancelled.add(doc_id)
            self._pending_or_active.discard(doc_id)

    def _wait_for_voice_idle(self) -> None:
        """Yield briefly between batches while real-time voice inference holds a slot."""
        waited = 0.0
        max_wait = 1.5
        while not self._stop_event.is_set() and waited < max_wait:
            in_flight = getattr(self._model_manager, "in_flight_inference_count", 0)
            if in_flight <= 0:
                return
            time.sleep(0.05)
            waited += 0.05

    def enqueue_document(self, doc_id: UUID) -> bool:
        """Transition document to `queued` and enqueue onto the bounded worker queue."""
        self.start()
        session_factory = sessionmaker(
            bind=self._db_bind,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
        )

        with self._state_lock:
            if doc_id in self._pending_or_active:
                raise DocumentProcessingConflictError(
                    "Document processing is already queued or in progress."
                )
            self._cancelled.discard(doc_id)
            self._pending_or_active.add(doc_id)

        previous_status = "uploaded"
        db = session_factory()
        try:
            doc = db.get(Document, doc_id)
            if doc is None:
                raise DocumentProcessingConflictError("Document not found.")
            kb = db.get(KnowledgeBase, doc.knowledge_base_id)
            if kb is None or not kb.is_active:
                raise DocumentProcessingConflictError(
                    "Cannot process a document in an inactive knowledge base."
                )
            if doc.status in ("queued", "processing", "embedding"):
                raise DocumentProcessingConflictError(
                    f"Document is already '{doc.status}'."
                )

            previous_status = doc.status
            validate_document_transition(doc.status, "queued")
            doc.status = "queued"
            doc.processing_error = None
            doc.updated_at = utc_now()
            db.commit()

            try:
                self._queue.put_nowait(doc_id)
            except queue.Full as exc:
                doc.status = previous_status
                doc.updated_at = utc_now()
                db.commit()
                raise IngestionQueueFullError(
                    "Document ingestion queue is at capacity. Please retry shortly."
                ) from exc
            return True
        except Exception:
            with self._state_lock:
                self._pending_or_active.discard(doc_id)
            raise
        finally:
            db.close()

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if item is None:
                self._queue.task_done()
                break

            doc_id = item
            try:
                if self.is_cancelled(doc_id):
                    continue
                with self._state_lock:
                    self._active_doc_id = doc_id
                metrics = process_document_pipeline(
                    doc_id=doc_id,
                    db_bind=self._db_bind,
                    settings=self._settings,
                    embedding_provider=self._model_manager.get_embedding(),
                    is_cancelled=self.is_cancelled,
                    wait_for_voice_idle=self._wait_for_voice_idle,
                )
                if metrics is not None:
                    with self._state_lock:
                        self._metrics_by_doc[doc_id] = metrics
                        if len(self._metrics_by_doc) > 128:
                            oldest = next(iter(self._metrics_by_doc))
                            self._metrics_by_doc.pop(oldest, None)
            except Exception:
                logger.exception("Unhandled worker error ingesting doc_id=%s", doc_id)
            finally:
                with self._state_lock:
                    self._active_doc_id = None
                    self._pending_or_active.discard(doc_id)
                self._queue.task_done()

    def wait_until_idle(self, timeout: float = 15.0) -> bool:
        """Wait for queued ingestion work to finish (primarily for tests/smoke runs)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._state_lock:
                busy = bool(self._pending_or_active) or self._active_doc_id is not None
            if not busy and self._queue.empty():
                return True
            time.sleep(0.05)
        return False

    def get_last_metrics(self, doc_id: UUID) -> IngestionMetrics | None:
        """Return measured stage latencies for a completed run if retained."""
        with self._state_lock:
            return self._metrics_by_doc.get(doc_id)

    def status_summary(self) -> dict[str, Any]:
        """Return current queue status for health diagnostics without blocking."""
        with self._state_lock:
            return {
                "running": bool(self._worker is not None and self._worker.is_alive()),
                "queued_or_active_count": len(self._pending_or_active),
                "active_document_id": (
                    str(self._active_doc_id) if self._active_doc_id is not None else None
                ),
                "max_concurrent_jobs": max(1, int(self._settings.KNOWLEDGE_MAX_CONCURRENT_JOBS)),
                "queue_max_size": max(1, int(self._settings.KNOWLEDGE_QUEUE_MAX_SIZE)),
            }

    def shutdown(self, timeout: float = 5.0) -> None:
        """Stop the background worker cleanly during application shutdown."""
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=timeout)
        with self._state_lock:
            self._pending_or_active.clear()
            self._active_doc_id = None
