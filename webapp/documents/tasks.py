"""Celery tasks. Ingestion is the heavy, model-loading, write path; it never runs in the web process.

Failure policy
  InvalidDocument     -> permanent: document marked FAILED with a user-safe message, no retry.
  UpstreamUnavailable -> transient: retried with exponential backoff, FAILED after the last try.
  anything else       -> FAILED with a generic message; details go to the log only.
"""

from __future__ import annotations

import logging

from celery import shared_task
from django.utils import timezone

from rag_core.exceptions import InvalidDocument, RAGError, UpstreamUnavailable
from rag_core.service import get_service

from .models import Document

log = logging.getLogger(__name__)

MAX_RETRIES = 5


def enqueue_ingest(document_id: str) -> None:
    """Queue ingestion; a broker outage must never fail the upload request itself."""
    try:
        ingest_document.delay(str(document_id))
    except Exception:  # noqa: BLE001
        log.exception("could not enqueue ingestion for %s (left pending; use `reindex_documents`)", document_id)


def _fail(document_id: str, message: str) -> None:
    Document.objects.filter(pk=document_id).update(
        status=Document.Status.FAILED, error=message[:500], updated_at=timezone.now()
    )


def process_document(document_id: str, *, last_attempt: bool) -> str:
    """Run one ingestion attempt. Raises UpstreamUnavailable only when a retry is worthwhile."""
    try:
        doc = Document.objects.get(pk=document_id)
    except Document.DoesNotExist:
        return "missing"  # deleted before we got to it
    if doc.status == Document.Status.READY:
        return "already-ready"

    Document.objects.filter(pk=doc.pk).update(status=Document.Status.PROCESSING, error="")
    service = get_service()
    try:
        result = service.ingest_file(
            doc.file.path, owner_id=str(doc.owner_id), doc_id=str(doc.pk), filename=doc.original_name
        )
    except InvalidDocument as exc:
        _fail(document_id, str(exc))
        return "invalid"
    except UpstreamUnavailable:
        if not last_attempt:
            raise
        _fail(document_id, "A required service was unavailable. Please retry in a few minutes.")
        return "failed-upstream"
    except (RAGError, OSError, ValueError, RuntimeError):
        log.exception("ingestion failed for document %s", document_id)
        _fail(document_id, "Processing failed unexpectedly. Please try again or contact support.")
        return "failed"

    updated = Document.objects.filter(pk=doc.pk).update(
        status=Document.Status.READY,
        error="",
        chunk_count=result.chunks,
        image_count=result.images,
        page_count=result.pages,
        warnings=result.warnings,
        indexed_at=timezone.now(),
        updated_at=timezone.now(),
    )
    if not updated:  # deleted while we were indexing: don't leave orphaned vectors behind
        service.delete_document(str(doc.owner_id), str(doc.pk))
        return "deleted-during-ingest"
    return "ready"


@shared_task(bind=True, max_retries=MAX_RETRIES, time_limit=7200, soft_time_limit=6900)
def ingest_document(self, document_id: str) -> str:
    last = self.request.retries >= self.max_retries
    try:
        return process_document(document_id, last_attempt=last)
    except UpstreamUnavailable as exc:
        raise self.retry(exc=exc, countdown=min(30 * 2**self.request.retries, 600)) from exc


@shared_task(bind=True, max_retries=8)
def purge_document_data(self, owner_id: str, document_id: str) -> None:
    """Remove a deleted document's vectors and extracted images (idempotent)."""
    try:
        get_service().delete_document(owner_id, document_id)
    except UpstreamUnavailable as exc:
        raise self.retry(exc=exc, countdown=min(60 * 2**self.request.retries, 900)) from exc
