from django.db import IntegrityError, transaction
from rest_framework import mixins, status, viewsets
from rest_framework.decorators import action
from rest_framework.parsers import FormParser, MultiPartParser
from rest_framework.response import Response
from rest_framework.throttling import ScopedRateThrottle

from .models import Document
from .serializers import DocumentSerializer, DocumentUploadSerializer, DuplicateDocument
from .tasks import enqueue_ingest


class DocumentViewSet(
    mixins.ListModelMixin,
    mixins.RetrieveModelMixin,
    mixins.DestroyModelMixin,
    viewsets.GenericViewSet,
):
    """The caller's documents. Every query is scoped to request.user, so another user's
    document id behaves exactly like a non-existent one (404): no IDOR, no enumeration."""

    serializer_class = DocumentSerializer
    # The only endpoint with a request body is the multipart upload (JSON is not accepted).
    # Note: self.action is not yet set when DRF calls get_parsers(), so this must be class-level.
    parser_classes = [MultiPartParser, FormParser]

    def get_queryset(self):
        return Document.objects.filter(owner=self.request.user)

    def get_throttles(self):
        throttles = super().get_throttles()
        if self.action == "create":
            self.throttle_scope = "upload"
            throttles.append(ScopedRateThrottle())
        return throttles

    def create(self, request, *args, **kwargs):
        serializer = DocumentUploadSerializer(data=request.data, context={"request": request})
        serializer.is_valid(raise_exception=True)
        try:
            with transaction.atomic():
                document = serializer.save()
                transaction.on_commit(lambda: enqueue_ingest(str(document.pk)))
        except IntegrityError:  # concurrent duplicate upload
            raise DuplicateDocument() from None
        return Response(DocumentSerializer(document).data, status=status.HTTP_202_ACCEPTED)

    @action(detail=True, methods=["post"])
    def retry(self, request, pk=None):
        document = self.get_object()
        if document.status not in {Document.Status.FAILED, Document.Status.PENDING}:
            return Response({"detail": "Only failed or pending documents can be retried."}, status=409)
        Document.objects.filter(pk=document.pk).update(status=Document.Status.PENDING, error="")
        transaction.on_commit(lambda: enqueue_ingest(str(document.pk)))
        document.refresh_from_db()
        return Response(DocumentSerializer(document).data, status=status.HTTP_202_ACCEPTED)
