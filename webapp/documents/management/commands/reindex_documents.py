from django.core.management.base import BaseCommand

from webapp.documents.models import Document
from webapp.documents.tasks import enqueue_ingest


class Command(BaseCommand):
    help = (
        "Queue (re-)ingestion. Use after changing the embedding model/collection, or to recover "
        "documents left pending by a broker outage."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--status", nargs="+", default=["pending", "failed"],
            choices=[c for c, _ in Document.Status.choices] + ["all"],
        )

    def handle(self, *args, **options):
        qs = Document.objects.all()
        if "all" not in options["status"]:
            qs = qs.filter(status__in=options["status"])
        count = 0
        for pk in qs.values_list("pk", flat=True).iterator():
            Document.objects.filter(pk=pk).update(status=Document.Status.PENDING, error="")
            enqueue_ingest(str(pk))
            count += 1
        self.stdout.write(self.style.SUCCESS(f"Queued {count} document(s)."))
