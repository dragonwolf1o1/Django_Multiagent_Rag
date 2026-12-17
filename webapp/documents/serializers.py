from django.conf import settings
from django.db.models import Sum
from rest_framework import serializers
from rest_framework.exceptions import APIException

from rag_core.config import get_settings
from rag_core.exceptions import InvalidDocument
from rag_core.security.files import sanitize_filename, validate_file

from .models import Document


class DuplicateDocument(APIException):
    status_code = 409
    default_detail = "You have already uploaded this file."
    default_code = "duplicate"


class DocumentSerializer(serializers.ModelSerializer):
    class Meta:
        model = Document
        fields = [
            "id", "original_name", "kind", "size_bytes", "status", "error",
            "chunk_count", "image_count", "page_count", "warnings",
            "created_at", "indexed_at",
        ]  # fmt: skip
        read_only_fields = fields


class DocumentUploadSerializer(serializers.Serializer):
    file = serializers.FileField(allow_empty_file=False, max_length=255)

    def validate_file(self, upload):
        core = get_settings()
        try:
            self._validated = validate_file(
                upload,
                upload.name,
                max_bytes=core.max_upload_bytes,
                max_image_pixels=core.max_image_pixels,
            )
        except InvalidDocument as exc:
            raise serializers.ValidationError(str(exc)) from exc
        return upload

    def validate(self, attrs):
        user = self.context["request"].user
        info = self._validated

        if Document.objects.filter(owner=user, sha256=info.sha256).exclude(status="failed").exists():
            raise DuplicateDocument()

        used = Document.objects.filter(owner=user).aggregate(total=Sum("size_bytes"))["total"] or 0
        if used + info.size > settings.USER_STORAGE_QUOTA_MB * 1024 * 1024:
            raise serializers.ValidationError({"file": "Your storage quota has been reached."})
        return attrs

    def create(self, validated_data):
        upload, info = validated_data["file"], self._validated
        return Document.objects.create(
            owner=self.context["request"].user,
            file=upload,
            original_name=sanitize_filename(upload.name),
            kind=info.kind,
            mime=info.mime,
            size_bytes=info.size,
            sha256=info.sha256,
        )
