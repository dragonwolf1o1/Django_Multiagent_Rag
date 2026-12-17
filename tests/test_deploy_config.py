"""The shared .env template must load cleanly in EVERY consumer: systemd, docker compose
(python-dotenv rules), pydantic settings (rag_core + api) and Django."""

from __future__ import annotations

import os
import pathlib
import secrets
import subprocess
import sys

import pytest
from dotenv import dotenv_values

from api.settings import ApiSettings
from rag_core.config import Settings

ROOT = pathlib.Path(__file__).resolve().parent.parent


def filled_template() -> str:
    text = (ROOT / ".env.example").read_text()
    subs = {
        "__DJANGO_SECRET__": secrets.token_urlsafe(64),
        "__JWT_SECRET__": secrets.token_urlsafe(48),
        "__PG_PASSWORD__": secrets.token_urlsafe(24),
        "__REDIS_PASSWORD__": secrets.token_urlsafe(24),
        "__QDRANT_KEY__": secrets.token_urlsafe(32),
        "__ADMIN_PATH__": secrets.token_urlsafe(8),
        "__INSTALL_DIR__": "/opt/private-mmrag",
    }
    for token, value in subs.items():
        text = text.replace(token, value)
    return text


def systemd_parse(text: str) -> dict[str, str]:
    """systemd EnvironmentFile semantics: '#'/';' lines are comments, the rest is literal."""
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line[0] in "#;":
            continue
        key, _, value = line.partition("=")
        out[key] = value
    return out


@pytest.fixture
def env_file(tmp_path):
    path = tmp_path / ".env"
    path.write_text(filled_template())
    return path


def test_no_unfilled_tokens_and_no_inline_comments(env_file):
    parsed = systemd_parse(env_file.read_text())
    assert parsed, "template produced no variables"
    for key, value in parsed.items():
        assert "__" not in value, f"{key} still has a placeholder"
        assert "#" not in value, f"{key} has an inline comment: systemd would keep it in the value"


def test_systemd_and_dotenv_agree_on_every_value(env_file):
    sd = systemd_parse(env_file.read_text())
    dv = {k: (v or "") for k, v in dotenv_values(env_file).items()}
    assert sd == dv


def test_core_and_api_settings_accept_the_template(env_file, monkeypatch):
    for key in list(os.environ):  # isolate from the developer's shell
        if key.startswith(("RAG_", "API_")):
            monkeypatch.delenv(key)
    core = Settings(_env_file=env_file)
    assert core.offline is True and core.text_embedding_model == "BAAI/bge-m3"
    assert core.qdrant_api_key is not None and len(core.qdrant_api_key.get_secret_value()) >= 32
    api = ApiSettings(_env_file=env_file)
    api.validate_runtime()
    assert api.docs_enabled is False and api.redis_url.startswith("redis://:")


def test_django_boots_in_production_mode_with_the_template(env_file):
    env = {"PATH": os.environ["PATH"], **systemd_parse(env_file.read_text())}
    env["DJANGO_SETTINGS_MODULE"] = "webapp.settings"
    run = subprocess.run(  # noqa: S603
        [sys.executable, "manage.py", "check", "--deploy"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=120,
    )
    assert run.returncode == 0, run.stderr
    assert "W021" in run.stdout + run.stderr  # HSTS preload: intentionally left off
    flagged = [line for line in (run.stdout + run.stderr).splitlines() if "security.W" in line and "W021" not in line]
    assert flagged == [], flagged
