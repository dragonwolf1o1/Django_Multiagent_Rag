from django.core.management.base import BaseCommand, CommandError

from rag_core.exceptions import RAGError


class Command(BaseCommand):
    help = "Load the local models and create/verify the Qdrant collections (safe to re-run)."

    def handle(self, *args, **options):
        from rag_core.service import get_service

        try:
            service = get_service()
        except RAGError as exc:
            raise CommandError(str(exc)) from exc
        s = service.s
        self.stdout.write(self.style.SUCCESS(
            f"OK  text='{s.text_collection}' dim={service.store.text_dim}  "
            f"image='{s.image_collection}' dim={service.store.image_dim}  backend={s.embedding_backend}"
        ))
