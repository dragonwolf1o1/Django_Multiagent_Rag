import logging

from django.db import transaction
from django.db.models.signals import post_delete
from django.dispatch import receiver

from .models import Document

log = logging.getLogger(__name__)


@receiver(post_delete, sender=Document)
def cleanup_after_delete(sender, instance: Document, **kwargs) -> None:
    """Deleting a document (directly, or by cascade from its user) removes ALL derived data:
    the uploaded file, the vectors in Qdrant and the extracted images."""
    owner_id, doc_id = str(instance.owner_id), str(instance.pk)
    storage, name = instance.file.storage, instance.file.name

    def after_commit() -> None:
        from .tasks import purge_document_data

        if name:
            try:
                storage.delete(name)
            except OSError:
                log.exception("could not delete stored file for %s", doc_id)
        try:
            purge_document_data.delay(owner_id, doc_id)
        except Exception:  # noqa: BLE001
            log.exception("could not enqueue vector purge for %s", doc_id)

    transaction.on_commit(after_commit)
