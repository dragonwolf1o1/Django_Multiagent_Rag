import uuid

from django.conf import settings
from django.db import models


def upload_path(instance: "Document", filename: str) -> str:
    # Server-generated name: the client's filename never touches the filesystem.
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "bin"
    return f"{instance.owner_id}/{instance.id}.{ext}"


class Document(models.Model):
    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        PROCESSING = "processing", "Processing"
        READY = "ready", "Ready"
        FAILED = "failed", "Failed"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    owner = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="documents")
    file = models.FileField(upload_to=upload_path, max_length=255)
    original_name = models.CharField(max_length=255)
    kind = models.CharField(max_length=10)
    mime = models.CharField(max_length=100)
    size_bytes = models.PositiveBigIntegerField()
    sha256 = models.CharField(max_length=64)

    status = models.CharField(max_length=12, choices=Status.choices, default=Status.PENDING)
    error = models.CharField(max_length=500, blank=True)  # user-safe text only; details go to logs
    chunk_count = models.PositiveIntegerField(null=True, blank=True)
    image_count = models.PositiveIntegerField(null=True, blank=True)
    page_count = models.PositiveIntegerField(null=True, blank=True)
    warnings = models.JSONField(default=list, blank=True)

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    indexed_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [models.Index(fields=["owner", "status"]), models.Index(fields=["owner", "sha256"])]
        constraints = [
            models.UniqueConstraint(
                fields=["owner", "sha256"],
                condition=~models.Q(status="failed"),
                name="uniq_owner_sha256_unless_failed",
            )
        ]

    def __str__(self) -> str:
        return f"{self.original_name} ({self.status})"
