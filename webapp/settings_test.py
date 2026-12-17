"""Settings used by the test-suite only."""

import os
import tempfile

os.environ.setdefault("DJANGO_ENV", "test")
os.environ.setdefault("DJANGO_SECRET_KEY", "test-secret-" + "k" * 50)
os.environ.setdefault("API_JWT_SECRET", "j" * 48)

from .settings import *  # noqa: E402,F401,F403

DATABASES = {"default": {"ENGINE": "django.db.backends.sqlite3", "NAME": ":memory:"}}
PASSWORD_HASHERS = ["django.contrib.auth.hashers.MD5PasswordHasher"]
CELERY_TASK_ALWAYS_EAGER = True
CELERY_TASK_EAGER_PROPAGATES = False
MEDIA_ROOT = tempfile.mkdtemp(prefix="mmrag-test-uploads-")
ALLOWED_HOSTS = ["testserver", "localhost"]
