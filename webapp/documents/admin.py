from django.contrib import admin

from .models import Document


@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    """Metadata only. File contents are deliberately not reachable from the admin."""

    list_display = ("original_name", "owner", "kind", "status", "size_bytes", "created_at")
    list_filter = ("status", "kind")
    search_fields = ("original_name", "owner__username")
    exclude = ("file",)
    readonly_fields = [f.name for f in Document._meta.fields if f.name != "file"]

    def has_add_permission(self, request):
        return False
