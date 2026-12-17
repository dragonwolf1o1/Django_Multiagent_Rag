from __future__ import annotations

import json
import time

import jwt
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.settings import ApiSettings
from tests.helpers import make_pdf, png_bytes

SECRET = "s" * 48


def make_settings(**kw) -> ApiSettings:
    base = dict(
        _env_file=None,
        env="test",
        jwt_secret=SECRET,
        allowed_hosts="testserver",
        rate_limit_query_per_min=1000,
        rate_limit_search_per_min=1000,
    )
    base.update(kw)
    return ApiSettings(**base)


def token(user: object = 1, *, secret: str = SECRET, alg: str = "HS256", **extra) -> str:
    now = int(time.time())
    claims = {"user_id": user, "token_type": "access", "iat": now, "exp": now + 300, "jti": "abc"}
    claims.update(extra)
    claims = {k: v for k, v in claims.items() if v is not None}
    return jwt.encode(claims, secret, algorithm=alg)


def auth(user: object = 1, **kw) -> dict[str, str]:
    return {"Authorization": f"Bearer {token(user, **kw)}"}


@pytest.fixture
def seeded(service, tmp_path):
    pdf = make_pdf(
        tmp_path / "handbook.pdf",
        ["The library opens at nine in the morning and closes at six in the evening."],
        image=png_bytes("checker"),
    )
    service.ingest_file(pdf, owner_id="1", doc_id="doc-1", filename="handbook.pdf")
    return service


@pytest.fixture
def client(seeded):
    with TestClient(create_app(make_settings(), service=seeded)) as c:
        yield c


# ------------------------------------------------------------------------------- auth
def test_health_is_public_and_ready_reports_booleans(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    body = client.get("/readyz").json()
    assert body == {"status": "ready", "vector_db": True, "llm": True}


def test_missing_or_malformed_credentials(client):
    assert client.post("/v1/query", json={"question": "hi"}).status_code == 401
    assert client.post("/v1/query", json={"question": "hi"}, headers={"Authorization": "Basic abc"}).status_code == 401
    r = client.post("/v1/query", json={"question": "hi"}, headers={"Authorization": "Bearer nonsense"})
    assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize(
    "bad",
    [
        {"secret": "x" * 48},  # wrong signature
        {"exp": int(time.time()) - 3600},  # expired
        {"token_type": "refresh"},  # refresh tokens must not authenticate API calls
        {"exp": None},  # no expiry
        {"user_id": None},  # no subject
        {"user_id": "../../etc"},  # hostile id
        {"user_id": True},
    ],
)
def test_bad_tokens_rejected(client, bad):
    r = client.post("/v1/query", json={"question": "hi"}, headers=auth(**bad))
    assert r.status_code == 401


def test_algorithm_confusion_rejected(client):
    # HS512 token signed with the right secret, but the API pins HS256.
    r = client.post("/v1/query", json={"question": "hi"}, headers=auth(alg="HS512"))
    assert r.status_code == 401
    # unsigned "none" token
    forged = jwt.encode({"user_id": 1, "exp": int(time.time()) + 60}, None, algorithm="none")
    assert client.post("/v1/query", json={"question": "hi"}, headers={"Authorization": f"Bearer {forged}"}).status_code == 401


def test_audience_and_issuer_enforced(seeded):
    cfg = make_settings(jwt_audience="rag-api", jwt_issuer="django")
    with TestClient(create_app(cfg, service=seeded)) as c:
        body = {"question": "library hours"}
        assert c.post("/v1/query", json=body, headers=auth()).status_code == 401
        ok = auth(aud="rag-api", iss="django")
        assert c.post("/v1/query", json=body, headers=ok).status_code == 200
        assert c.post("/v1/query", json=body, headers=auth(aud="other", iss="django")).status_code == 401


def test_refuses_to_boot_with_weak_secret():
    with pytest.raises(RuntimeError):
        create_app(make_settings(jwt_secret="short"))
    with pytest.raises(RuntimeError):
        create_app(make_settings(jwt_secret=""))


# -------------------------------------------------------------------------- query path
def test_query_returns_grounded_answer_with_citations(client):
    r = client.post("/v1/query", json={"question": "When does the library open?"}, headers=auth())
    assert r.status_code == 200
    data = r.json()
    assert data["answer"] == "Stub answer [1]."
    assert data["sources"][0]["ref"] == 1
    assert data["sources"][0]["filename"] == "handbook.pdf" and data["sources"][0]["page"] == 1
    assert "nine in the morning" in data["sources"][0]["snippet"]
    assert data["request_id"] == r.headers["x-request-id"]
    assert all("asset_key" not in img and not img["url"].startswith("/home") for img in data["images"])


def test_other_users_see_nothing(client, llm):
    r = client.post("/v1/query", json={"question": "library hours opens"}, headers=auth(2))
    data = r.json()
    assert data["sources"] == [] and data["images"] == []
    assert "couldn't find" in data["answer"]
    # No answer generation without grounding context (the only call is ingestion-time captioning).
    assert not [c for c in llm.calls if c[0] in ("chat", "stream")]


def test_prompt_contains_numbered_sources_and_guardrails(client, llm):
    client.post("/v1/query", json={"question": "library hours"}, headers=auth())
    kind, _model, messages = llm.calls[-1]
    assert kind == "chat"
    system, user = messages
    assert "untrusted data" in system["content"]
    assert '<source id="1" file="handbook.pdf" page="1">' in user["content"]


def test_streaming_sse(client):
    with client.stream("POST", "/v1/query/stream", json={"question": "library hours"}, headers=auth()) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        raw = "".join(r.iter_text())
    events = [blk for blk in raw.split("\n\n") if blk]
    names = [e.split("\n")[0] for e in events]
    assert names[0] == "event: sources" and names[-1] == "event: done"
    tokens = [json.loads(e.split("data: ")[1])["t"] for e in events if e.startswith("event: token")]
    assert "".join(tokens) == "Stub answer [1]."


def test_validation_errors_do_not_echo_input(client):
    secret_text = "my private question " * 200  # > max length
    r = client.post("/v1/query", json={"question": secret_text}, headers=auth())
    assert r.status_code == 422
    assert "private question" not in r.text
    assert client.post("/v1/query", json={"question": "ok", "bogus": 1}, headers=auth()).status_code == 422
    assert client.post("/v1/query", json={"question": "ok", "doc_ids": ["../x"]}, headers=auth()).status_code == 422
    assert client.post("/v1/query", json={"question": "ok", "top_k": 999}, headers=auth()).status_code == 422


def test_search_endpoint(client):
    r = client.post("/v1/search", json={"query": "library morning"}, headers=auth())
    assert r.status_code == 200 and r.json()["sources"][0]["filename"] == "handbook.pdf"
    assert client.post("/v1/search", json={"query": "library morning"}, headers=auth(2)).json()["sources"] == []


# ------------------------------------------------------------------------------ images
def test_image_serving_and_isolation(client):
    imgs = client.post("/v1/search", json={"query": "anything"}, headers=auth()).json()["images"]
    assert imgs, "the PDF's embedded image should be retrievable"
    url = imgs[0]["url"]
    ok = client.get(url, headers=auth())
    assert ok.status_code == 200
    assert ok.headers["content-type"] in {"image/jpeg", "image/png"}
    assert ok.headers["x-content-type-options"] == "nosniff"
    assert ok.headers["cache-control"].startswith("private")
    assert client.get(url, headers=auth(2)).status_code == 404  # not yours == not found
    assert client.get(url).status_code == 401
    assert client.get("/v1/images/not-a-uuid", headers=auth()).status_code == 422
    assert client.get("/v1/images/" + "0" * 8 + "-0000-0000-0000-" + "0" * 12, headers=auth()).status_code == 404


def test_image_to_image_search(client):
    files = {"file": ("q.png", png_bytes("checker"), "image/png")}
    r = client.post("/v1/search/image", files=files, headers=auth())
    assert r.status_code == 200 and len(r.json()["images"]) == 1
    bad = {"file": ("q.png", b"definitely not an image", "image/png")}
    assert client.post("/v1/search/image", files=bad, headers=auth()).status_code == 422
    assert client.post("/v1/search/image", files=files, headers=auth(2)).json()["images"] == []


# --------------------------------------------------------------------------- hardening
def test_rate_limit_per_user(seeded):
    cfg = make_settings(rate_limit_query_per_min=3)
    with TestClient(create_app(cfg, service=seeded)) as c:
        codes = [c.post("/v1/query", json={"question": "library"}, headers=auth(1)).status_code for _ in range(4)]
        assert codes == [200, 200, 200, 429]
        limited = c.post("/v1/query", json={"question": "library"}, headers=auth(1))
        assert int(limited.headers["retry-after"]) >= 1
        assert c.post("/v1/query", json={"question": "library"}, headers=auth(2)).status_code == 200  # separate bucket


def test_security_headers_and_hidden_docs(client):
    r = client.get("/healthz")
    h = r.headers
    assert h["x-content-type-options"] == "nosniff" and h["x-frame-options"] == "DENY"
    assert h["referrer-policy"] == "no-referrer" and h["cache-control"] == "no-store"
    assert "default-src 'none'" in h["content-security-policy"]
    assert client.get("/docs").status_code == 404 and client.get("/openapi.json").status_code == 404


def test_request_id_is_propagated_only_if_well_formed(client):
    assert client.get("/healthz", headers={"X-Request-ID": "trace-12345678"}).headers["x-request-id"] == "trace-12345678"
    evil = client.get("/healthz", headers={"X-Request-ID": "a\r\nSet-Cookie: x=1"})
    assert "set-cookie" not in evil.headers


def test_host_header_allow_list(client):
    assert client.get("/healthz", headers={"Host": "evil.example"}).status_code == 400


def test_body_size_limit(seeded):
    cfg = make_settings(max_body_mb=1)
    with TestClient(create_app(cfg, service=seeded)) as c:
        big = {"file": ("q.png", b"\x89PNG\r\n\x1a\n" + b"0" * (2 * 1024 * 1024), "image/png")}
        assert c.post("/v1/search/image", files=big, headers=auth()).status_code == 413


def test_upstream_outage_is_503_without_details(seeded, llm):
    async def boom(model, messages):
        from rag_core.exceptions import UpstreamUnavailable

        raise UpstreamUnavailable("The language model service is unavailable.")

    llm.chat = boom
    with TestClient(create_app(make_settings(), service=seeded)) as c:
        r = c.post("/v1/query", json={"question": "library hours"}, headers=auth())
        assert r.status_code == 503 and r.headers["retry-after"] == "5"
        assert "ollama" not in r.text.lower() and "127.0.0.1" not in r.text


def test_cors_disabled_by_default_and_strict_when_enabled(seeded):
    with TestClient(create_app(make_settings(), service=seeded)) as c:
        r = c.options("/v1/query", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
        assert "access-control-allow-origin" not in r.headers
    with TestClient(create_app(make_settings(cors_origins="https://app.example"), service=seeded)) as c:
        ok = c.options("/v1/query", headers={"Origin": "https://app.example", "Access-Control-Request-Method": "POST"})
        assert ok.headers["access-control-allow-origin"] == "https://app.example"
        evil = c.options("/v1/query", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
        assert "access-control-allow-origin" not in evil.headers
