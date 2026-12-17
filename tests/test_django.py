"""Django write-path tests, plus the Django -> Celery -> Qdrant -> FastAPI end-to-end flow."""

from __future__ import annotations

import pytest
from django.contrib.auth import get_user_model
from django.core.cache import cache
from django.core.files.uploadedfile import SimpleUploadedFile
from fastapi.testclient import TestClient
from rest_framework.test import APIClient

from api.main import create_app
from api.settings import ApiSettings
from rag_core.exceptions import UpstreamUnavailable
from tests.helpers import make_pdf, png_bytes
from webapp.documents.models import Document
from webapp.documents.tasks import process_document

pytestmark = pytest.mark.django_db
PASSWORD = "Str0ng-and-long-passphrase"


@pytest.fixture(autouse=True)
def _wire(service, settings, tmp_path, monkeypatch):
    settings.MEDIA_ROOT = tmp_path / "uploads"
    monkeypatch.setattr("webapp.documents.tasks.get_service", lambda: service)
    cache.clear()  # DRF throttles live in the cache


@pytest.fixture
def users():
    User = get_user_model()
    return (
        User.objects.create_user("alice", password=PASSWORD),
        User.objects.create_user("bob", password=PASSWORD),
    )


def login(username: str) -> tuple[APIClient, str]:
    client = APIClient()
    r = client.post("/api/auth/token/", {"username": username, "password": PASSWORD}, format="json")
    assert r.status_code == 200, r.content
    access = r.json()["access"]
    client.credentials(HTTP_AUTHORIZATION=f"Bearer {access}")
    return client, access


def txt(name="notes.txt", text="The cafeteria serves lunch from noon until two in the afternoon."):
    return SimpleUploadedFile(name, text.encode(), content_type="text/plain")


def upload(client, file, capture):
    with capture(execute=True):
        return client.post("/api/documents/", {"file": file}, format="multipart")


@pytest.fixture
def fastapi_client(service, settings):
    cfg = ApiSettings(
        _env_file=None, env="test", jwt_secret=settings.SIMPLE_JWT["SIGNING_KEY"], allowed_hosts="testserver"
    )
    with TestClient(create_app(cfg, service=service)) as c:
        yield c


# ------------------------------------------------------------------------ end to end
def test_django_token_upload_ingest_then_fastapi_answers(users, django_capture_on_commit_callbacks, fastapi_client, settings):
    alice, token = login("alice")
    r = upload(alice, txt(), django_capture_on_commit_callbacks)
    assert r.status_code == 202 and r.json()["status"] == "pending"
    doc_id = r.json()["id"]

    detail = alice.get(f"/api/documents/{doc_id}/").json()
    assert detail["status"] == "ready" and detail["chunk_count"] >= 1 and detail["error"] == ""

    # stored under a server-generated name, never the client's filename
    stored = list((settings.MEDIA_ROOT / str(users[0].pk)).iterdir())
    assert [p.name for p in stored] == [f"{doc_id}.txt"]
    assert oct(stored[0].stat().st_mode & 0o777) == "0o600"

    # A token minted by Django is accepted by FastAPI, and scopes retrieval to this user.
    headers = {"Authorization": f"Bearer {token}"}
    body = fastapi_client.post("/v1/query", json={"question": "when is lunch served?"}, headers=headers).json()
    assert body["sources"] and body["sources"][0]["doc_id"] == doc_id
    assert "noon" in body["sources"][0]["snippet"]

    _bob, bob_token = login("bob")
    bob_body = fastapi_client.post(
        "/v1/query", json={"question": "when is lunch served?"}, headers={"Authorization": f"Bearer {bob_token}"}
    ).json()
    assert bob_body["sources"] == []


def test_refresh_token_cannot_call_apis(users, fastapi_client):
    client = APIClient()
    pair = client.post("/api/auth/token/", {"username": "alice", "password": PASSWORD}, format="json").json()
    bad = {"Authorization": f"Bearer {pair['refresh']}"}
    assert client.get("/api/documents/", HTTP_AUTHORIZATION=bad["Authorization"]).status_code == 401
    assert fastapi_client.post("/v1/search", json={"query": "x"}, headers=bad).status_code == 401


def test_pdf_with_image_through_django(users, django_capture_on_commit_callbacks, tmp_path):
    pdf = make_pdf(tmp_path / "r.pdf", ["Annual report body text for the department."], image=png_bytes("checker"))
    alice, _ = login("alice")
    f = SimpleUploadedFile("Annual Report.pdf", pdf.read_bytes(), content_type="application/pdf")
    doc = upload(alice, f, django_capture_on_commit_callbacks).json()
    detail = alice.get(f"/api/documents/{doc['id']}/").json()
    assert detail["status"] == "ready" and detail["image_count"] == 1 and detail["page_count"] == 1
    assert detail["original_name"] == "Annual Report.pdf"


# --------------------------------------------------------------------- access control
def test_unauthenticated_is_rejected(users):
    c = APIClient()
    assert c.get("/api/documents/").status_code == 401
    assert c.post("/api/documents/", {"file": txt()}, format="multipart").status_code == 401


def test_users_cannot_see_or_touch_each_others_documents(users, django_capture_on_commit_callbacks):
    alice, _ = login("alice")
    bob, _ = login("bob")
    doc_id = upload(alice, txt(), django_capture_on_commit_callbacks).json()["id"]
    assert bob.get(f"/api/documents/{doc_id}/").status_code == 404
    assert bob.delete(f"/api/documents/{doc_id}/").status_code == 404
    assert bob.post(f"/api/documents/{doc_id}/retry/").status_code == 404
    assert bob.get("/api/documents/").json()["count"] == 0
    assert alice.get("/api/documents/").json()["count"] == 1
    assert Document.objects.filter(pk=doc_id).exists()


# ------------------------------------------------------------------ upload validation
@pytest.mark.parametrize(
    "name,content,expected",
    [
        ("tool.exe", b"MZ\x90\x00\x03", "Unsupported file type"),
        ("fake.pdf", b"this is plain text, not a pdf", "does not match"),
        ("evil.docx", b"PK\x03\x04 not really a zip", "valid .docx"),
        ("empty.txt", b"", "empty"),
        ("bin.txt", b"abc\x00\x01\x02def", "does not match"),
    ],
)
def test_bad_uploads_rejected_cleanly(users, settings, name, content, expected):
    alice, _ = login("alice")
    r = alice.post("/api/documents/", {"file": SimpleUploadedFile(name, content)}, format="multipart")
    assert r.status_code == 400
    assert expected.lower() in str(r.json()).lower()
    assert Document.objects.count() == 0
    assert not settings.MEDIA_ROOT.exists() or not any(settings.MEDIA_ROOT.rglob("*.*"))


def test_oversized_upload_rejected(users, monkeypatch):
    from rag_core.config import get_settings

    monkeypatch.setenv("RAG_MAX_UPLOAD_MB", "1")
    get_settings.cache_clear()
    try:
        alice, _ = login("alice")
        big = SimpleUploadedFile("big.txt", b"a" * (1024 * 1024 + 10))
        r = alice.post("/api/documents/", {"file": big}, format="multipart")
        assert r.status_code == 400 and "larger than 1 MB" in str(r.json())
    finally:
        monkeypatch.undo()
        get_settings.cache_clear()


def test_duplicate_upload_conflicts(users, django_capture_on_commit_callbacks):
    alice, _ = login("alice")
    bob, _ = login("bob")
    assert upload(alice, txt(), django_capture_on_commit_callbacks).status_code == 202
    assert upload(alice, txt("renamed.txt"), django_capture_on_commit_callbacks).status_code == 409
    assert upload(bob, txt(), django_capture_on_commit_callbacks).status_code == 202  # per-user, not global


def test_storage_quota(users, settings):
    settings.USER_STORAGE_QUOTA_MB = 0
    alice, _ = login("alice")
    r = alice.post("/api/documents/", {"file": txt()}, format="multipart")
    assert r.status_code == 400 and "quota" in str(r.json()).lower()


def test_login_is_throttled(users):
    c = APIClient()
    codes = [
        c.post("/api/auth/token/", {"username": "alice", "password": "wrong"}, format="json").status_code
        for _ in range(12)
    ]
    assert codes[:10] == [401] * 10 and 429 in codes[10:]


# ------------------------------------------------------------------ failure handling
def test_corrupt_document_fails_with_safe_message_and_can_be_retried(users, django_capture_on_commit_callbacks):
    alice, _ = login("alice")
    bad = SimpleUploadedFile("bad.pdf", b"%PDF-1.7\nnot actually a pdf", content_type="application/pdf")
    doc_id = upload(alice, bad, django_capture_on_commit_callbacks).json()["id"]
    detail = alice.get(f"/api/documents/{doc_id}/").json()
    assert detail["status"] == "failed"
    assert detail["error"] and "/" not in detail["error"] and "Traceback" not in detail["error"]

    with django_capture_on_commit_callbacks(execute=True):
        r = alice.post(f"/api/documents/{doc_id}/retry/")
    assert r.status_code == 202
    assert alice.get(f"/api/documents/{doc_id}/").json()["status"] == "failed"  # still corrupt

    # a failed upload may be re-uploaded (the unique rule ignores failed rows)
    assert upload(alice, SimpleUploadedFile("bad.pdf", b"%PDF-1.7\nnot actually a pdf"), django_capture_on_commit_callbacks).status_code == 202


def test_retry_refused_for_ready_documents(users, django_capture_on_commit_callbacks):
    alice, _ = login("alice")
    doc_id = upload(alice, txt(), django_capture_on_commit_callbacks).json()["id"]
    assert alice.post(f"/api/documents/{doc_id}/retry/").status_code == 409


def test_transient_outage_retries_then_fails_gracefully(users, service, monkeypatch):
    doc = Document.objects.create(
        owner=users[0], file="x/y.txt", original_name="y.txt", kind="text", mime="text/plain", size_bytes=3, sha256="a" * 64
    )

    def down(*a, **k):
        raise UpstreamUnavailable("The vector database is unavailable.")

    monkeypatch.setattr(service, "ingest_file", down)
    with pytest.raises(UpstreamUnavailable):  # not the last attempt: let Celery retry
        process_document(str(doc.pk), last_attempt=False)
    assert process_document(str(doc.pk), last_attempt=True) == "failed-upstream"
    doc.refresh_from_db()
    assert doc.status == "failed" and "unavailable" in doc.error.lower() and "vector" not in doc.error.lower()


def test_missing_document_is_a_noop(users):
    assert process_document("00000000-0000-0000-0000-000000000000", last_attempt=True) == "missing"


def test_document_deleted_mid_ingest_leaves_no_orphans(users, service, monkeypatch, tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("Orphan candidate text that will be indexed.")
    doc = Document.objects.create(
        owner=users[0], file="x/a.txt", original_name="a.txt", kind="text", mime="text/plain", size_bytes=3, sha256="b" * 64
    )
    real = service.ingest_file

    def racy(path, **kw):
        result = real(f, **kw)  # index for real
        Document.objects.filter(pk=kw["doc_id"]).delete()  # user deletes it meanwhile
        return result

    monkeypatch.setattr(service, "ingest_file", racy)
    assert process_document(str(doc.pk), last_attempt=True) == "deleted-during-ingest"
    assert service.store.count_document(str(users[0].pk), str(doc.pk)) == 0


# ----------------------------------------------------------------------- deletion
def test_delete_removes_file_vectors_and_images(users, service, settings, django_capture_on_commit_callbacks, tmp_path):
    pdf = make_pdf(tmp_path / "d.pdf", ["Delete me thoroughly please."], image=png_bytes("vgrad"))
    alice, _ = login("alice")
    f = SimpleUploadedFile("d.pdf", pdf.read_bytes(), content_type="application/pdf")
    doc_id = upload(alice, f, django_capture_on_commit_callbacks).json()["id"]
    owner = str(users[0].pk)
    assert service.store.count_document(owner, doc_id) > 0
    stored = settings.MEDIA_ROOT / owner / f"{doc_id}.pdf"
    assets = service.assets.root / owner / doc_id
    assert stored.exists() and assets.exists()

    with django_capture_on_commit_callbacks(execute=True):
        assert alice.delete(f"/api/documents/{doc_id}/").status_code == 204
    assert service.store.count_document(owner, doc_id) == 0
    assert not stored.exists() and not assets.exists()
    assert alice.get(f"/api/documents/{doc_id}/").status_code == 404


def test_deleting_a_user_purges_all_their_data(users, service, django_capture_on_commit_callbacks):
    alice, _ = login("alice")
    doc_id = upload(alice, txt(), django_capture_on_commit_callbacks).json()["id"]
    owner = str(users[0].pk)
    assert service.store.count_document(owner, doc_id) > 0
    with django_capture_on_commit_callbacks(execute=True):
        users[0].delete()
    assert service.store.count_document(owner, doc_id) == 0
