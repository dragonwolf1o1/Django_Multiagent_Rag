import os

from django.contrib import admin
from django.http import JsonResponse
from django.urls import include, path
from rest_framework.throttling import ScopedRateThrottle
from rest_framework_simplejwt.views import TokenObtainPairView, TokenRefreshView

# Move the admin off the well-known path in production:  DJANGO_ADMIN_URL=my-secret-path/
ADMIN_URL = os.environ.get("DJANGO_ADMIN_URL", "admin/")


class ThrottledTokenObtainPairView(TokenObtainPairView):
    """Login with a strict per-IP throttle (brute-force protection)."""

    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "login"


class ThrottledTokenRefreshView(TokenRefreshView):
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "login"


def healthz(_request):
    return JsonResponse({"status": "ok"})


urlpatterns = [
    path("healthz", healthz),
    path(ADMIN_URL, admin.site.urls),
    path("api/auth/token/", ThrottledTokenObtainPairView.as_view(), name="token_obtain_pair"),
    path("api/auth/token/refresh/", ThrottledTokenRefreshView.as_view(), name="token_refresh"),
    path("api/", include("webapp.documents.urls")),
]
